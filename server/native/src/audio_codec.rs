use std::io::Cursor;

use audiopus::coder::{Decoder as OpusDecoder, Encoder as OpusEncoder};
use audiopus::{Application, Bitrate, Channels as OpusChannels, SampleRate as OpusSampleRate};
use mp3lame_encoder::{Bitrate as Mp3Bitrate, Builder as Mp3Builder, MonoPcm, Quality as Mp3Quality};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use ogg::reading::PacketReader;
use ogg::writing::{PacketWriteEndInfo, PacketWriter};

fn pcm_bytes_to_i16(pcm: &[u8]) -> Result<Vec<i16>> {
    if pcm.len() % 2 != 0 {
        return Err(Error::from_reason("PCM16 buffer length must be even"));
    }
    let mut samples = Vec::with_capacity(pcm.len() / 2);
    for chunk in pcm.chunks_exact(2) {
        samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(samples)
}

fn map_opus_sample_rate(sample_rate: u32) -> Result<OpusSampleRate> {
    match sample_rate {
        8000 => Ok(OpusSampleRate::Hz8000),
        12000 => Ok(OpusSampleRate::Hz12000),
        16000 => Ok(OpusSampleRate::Hz16000),
        24000 => Ok(OpusSampleRate::Hz24000),
        48000 => Ok(OpusSampleRate::Hz48000),
        _ => Err(Error::from_reason(format!(
            "Unsupported Opus sample rate {sample_rate} (expected 8000/12000/16000/24000/48000)"
        ))),
    }
}

/// Encode 16-bit little-endian mono PCM into an RFC 7845 Ogg Opus stream (zero FFmpeg).
/// Native 24 kHz support with zero resampling; ~12x smaller than WAV at 32 kbps.
#[napi]
pub fn encode_pcm16_to_opus(
    pcm: Buffer,
    sample_rate: u32,
    bitrate_bps: Option<u32>,
) -> Result<Buffer> {
    let samples = pcm_bytes_to_i16(pcm.as_ref())?;
    let opus_sr = map_opus_sample_rate(sample_rate)?;
    let mut encoder = OpusEncoder::new(opus_sr, OpusChannels::Mono, Application::Audio)
        .map_err(|e| Error::from_reason(format!("Opus encoder init failed: {e}")))?;

    let target_bps = bitrate_bps.unwrap_or(32_000).clamp(12_000, 128_000) as i32;
    encoder
        .set_bitrate(Bitrate::BitsPerSecond(target_bps))
        .map_err(|e| Error::from_reason(format!("Opus set_bitrate failed: {e}")))?;

    let lookahead = encoder.lookahead().unwrap_or(0) as u32;
    let pre_skip_48k = ((lookahead as u64) * 48_000 / (sample_rate as u64)).min(u16::MAX as u64) as u16;

    // 20 ms frame size at input sample rate (480 samples @ 24 kHz = 960 granule ticks @ 48 kHz)
    let frame_samples = (sample_rate / 50) as usize;
    let granule_step_48k: u64 = 960;
    let serial: u32 = 0x5157_454E; // "QWEN"

    let mut out = Cursor::new(Vec::<u8>::with_capacity(pcm.len() / 8 + 1024));
    let mut writer = PacketWriter::new(&mut out);

    // 1. RFC 7845 OpusHead identification header (19 bytes)
    let mut head = Vec::with_capacity(19);
    head.extend_from_slice(b"OpusHead");
    head.push(1); // version
    head.push(1); // mono channel count
    head.extend_from_slice(&pre_skip_48k.to_le_bytes());
    head.extend_from_slice(&sample_rate.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes()); // output gain
    head.push(0); // channel mapping family 0
    writer
        .write_packet(head, serial, PacketWriteEndInfo::EndPage, 0)
        .map_err(|e| Error::from_reason(format!("Ogg OpusHead write failed: {e}")))?;

    // 2. RFC 7845 OpusTags comment header
    let vendor = b"ncnn-image-studio";
    let mut tags = Vec::with_capacity(16 + vendor.len());
    tags.extend_from_slice(b"OpusTags");
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes()); // 0 user comments
    writer
        .write_packet(tags, serial, PacketWriteEndInfo::EndPage, 0)
        .map_err(|e| Error::from_reason(format!("Ogg OpusTags write failed: {e}")))?;

    // 3. Encode 20 ms Opus frames + one flush frame covering lookahead
    let total_48k_samples = (samples.len() as u64) * 48_000 / (sample_rate as u64);
    let final_granule = (pre_skip_48k as u64) + total_48k_samples;
    let total_input_with_pad = samples.len() + (lookahead as usize);
    let num_frames = total_input_with_pad.div_ceil(frame_samples).max(1);

    let mut frame_buf = vec![0i16; frame_samples];
    let mut packet_buf = vec![0u8; 4000];

    for idx in 0..num_frames {
        let start = idx * frame_samples;
        frame_buf.fill(0);
        if start < samples.len() {
            let copy_len = (samples.len() - start).min(frame_samples);
            frame_buf[..copy_len].copy_from_slice(&samples[start..start + copy_len]);
        }
        let encoded_len = encoder
            .encode(&frame_buf, &mut packet_buf)
            .map_err(|e| Error::from_reason(format!("Opus frame encode failed: {e}")))?;

        let is_last = idx + 1 == num_frames;
        let granule = if is_last {
            final_granule
        } else {
            ((idx as u64) + 1) * granule_step_48k
        };
        let end_info = if is_last {
            PacketWriteEndInfo::EndStream
        } else {
            PacketWriteEndInfo::NormalPacket
        };
        writer
            .write_packet(packet_buf[..encoded_len].to_vec(), serial, end_info, granule)
            .map_err(|e| Error::from_reason(format!("Ogg Opus packet write failed: {e}")))?;
    }

    Ok(Buffer::from(out.into_inner()))
}

fn map_mp3_bitrate(bitrate_kbps: u32) -> Mp3Bitrate {
    match bitrate_kbps {
        0..=40 => Mp3Bitrate::Kbps32,
        41..=56 => Mp3Bitrate::Kbps48,
        57..=80 => Mp3Bitrate::Kbps64,
        81..=112 => Mp3Bitrate::Kbps96,
        113..=160 => Mp3Bitrate::Kbps128,
        _ => Mp3Bitrate::Kbps192,
    }
}

/// Encode 16-bit little-endian mono PCM into an MP3 stream using statically linked LAME (zero FFmpeg).
#[napi]
pub fn encode_pcm16_to_mp3(
    pcm: Buffer,
    sample_rate: u32,
    bitrate_kbps: Option<u32>,
) -> Result<Buffer> {
    let samples = pcm_bytes_to_i16(pcm.as_ref())?;
    let mut builder = Mp3Builder::new()
        .ok_or_else(|| Error::from_reason("Failed to create LAME MP3 encoder"))?;
    builder
        .set_num_channels(1)
        .map_err(|e| Error::from_reason(format!("MP3 set_num_channels failed: {e:?}")))?;
    builder
        .set_sample_rate(sample_rate)
        .map_err(|e| Error::from_reason(format!("MP3 set_sample_rate failed: {e:?}")))?;
    builder
        .set_brate(map_mp3_bitrate(bitrate_kbps.unwrap_or(64)))
        .map_err(|e| Error::from_reason(format!("MP3 set_brate failed: {e:?}")))?;
    builder
        .set_quality(Mp3Quality::Good)
        .map_err(|e| Error::from_reason(format!("MP3 set_quality failed: {e:?}")))?;

    let mut encoder = builder
        .build()
        .map_err(|e| Error::from_reason(format!("MP3 encoder build failed: {e:?}")))?;

    let mut mp3_out = Vec::with_capacity(mp3lame_encoder::max_required_buffer_size(samples.len()));
    let input = MonoPcm(&samples);
    let encoded = encoder
        .encode(input, mp3_out.spare_capacity_mut())
        .map_err(|e| Error::from_reason(format!("MP3 encode failed: {e:?}")))?;
    // SAFETY: `encoder.encode` initialized `encoded` bytes in `spare_capacity_mut()`.
    unsafe {
        mp3_out.set_len(mp3_out.len() + encoded);
    }

    let mut flush_buf = Vec::with_capacity(7200);
    let flushed = encoder
        .flush::<mp3lame_encoder::FlushNoGap>(flush_buf.spare_capacity_mut())
        .map_err(|e| Error::from_reason(format!("MP3 flush failed: {e:?}")))?;
    // SAFETY: `encoder.flush` initialized `flushed` bytes in `spare_capacity_mut()`.
    unsafe {
        flush_buf.set_len(flushed);
    }
    mp3_out.extend_from_slice(&flush_buf);

    Ok(Buffer::from(mp3_out))
}

/// Decode an RFC 7845 Ogg Opus stream into a 24 kHz 16-bit mono RIFF/WAVE buffer (zero FFmpeg).
/// Enables lossless round-trip reuse of `.opus` clips as `ref_audio` for Qwen3-TTS cloning.
#[napi]
pub fn decode_opus_to_wav(ogg_opus: Buffer) -> Result<Buffer> {
    let mut reader = PacketReader::new(Cursor::new(ogg_opus.as_ref()));
    let mut decoder = OpusDecoder::new(OpusSampleRate::Hz24000, OpusChannels::Mono)
        .map_err(|e| Error::from_reason(format!("Opus decoder init failed: {e}")))?;

    let mut pre_skip_24k: usize = 0;
    let mut all_samples: Vec<i16> = Vec::new();
    // Max Opus frame at 24 kHz is 120 ms = 2880 samples
    let mut frame_buf = vec![0i16; 2880];

    while let Some(pkt) = reader
        .read_packet()
        .map_err(|e| Error::from_reason(format!("Ogg Opus read failed: {e}")))?
    {
        let data = pkt.data;
        if data.starts_with(b"OpusHead") {
            if data.len() >= 12 {
                let pre_skip_48k = u16::from_le_bytes([data[10], data[11]]) as usize;
                pre_skip_24k = pre_skip_48k / 2;
            }
            continue;
        }
        if data.starts_with(b"OpusTags") || data.is_empty() {
            continue;
        }
        let decoded = decoder
            .decode(Some(data.as_slice()), frame_buf.as_mut_slice(), false)
            .map_err(|e| Error::from_reason(format!("Opus decode failed: {e}")))?;
        all_samples.extend_from_slice(&frame_buf[..decoded]);
    }

    let trimmed = if pre_skip_24k < all_samples.len() {
        &all_samples[pre_skip_24k..]
    } else {
        &all_samples[..]
    };

    let sample_rate: u32 = 24_000;
    let pcm_bytes = (trimmed.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + pcm_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + pcm_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&pcm_bytes.to_le_bytes());
    for &s in trimmed {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    Ok(Buffer::from(wav))
}
