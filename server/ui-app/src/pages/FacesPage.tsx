import { useId, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  Plus,
  ScanFace,
  Search,
  ShieldCheck,
  Trash2,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import type { FaceIdentityRecord, FaceMatchMode, FaceVerifyResponse } from "../api/types";
import { ModalDialog } from "../components/ModalDialog";
import { SmartImage } from "../components/SmartImage";
import { showToast } from "../stores/toastStore";

export function FacesPage() {
  const qc = useQueryClient();
  const anchorInputRef = useRef<HTMLInputElement>(null);
  const probeInputRef = useRef<HTMLInputElement>(null);

  const searchInputId = useId();
  const faceIdInputId = useId();
  const nameInputId = useId();
  const assetSelectId = useId();
  const descInputId = useId();
  const thresholdInputId = useId();
  const matchModeName = useId();

  const [query, setQuery] = useState("");
  const [registerOpen, setRegisterOpen] = useState(false);

  // Registration form state
  const [faceId, setFaceId] = useState("");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [assetId, setAssetId] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  const [anchorUrls, setAnchorUrls] = useState<string[]>([]);
  const [uploadingAnchor, setUploadingAnchor] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  // Interactive verification panel state
  const [verifyTarget, setVerifyTarget] = useState<FaceIdentityRecord | null>(null);
  const [probeUrl, setProbeUrl] = useState("");
  const [threshold, setThreshold] = useState("0.72");
  const [matchMode, setMatchMode] = useState<FaceMatchMode>("best");
  const [uploadingProbe, setUploadingProbe] = useState(false);
  const [verifyResult, setVerifyResult] = useState<FaceVerifyResponse | null>(null);

  const facesQuery = useQuery({
    queryKey: ["faces"],
    queryFn: () => api.listFaces(),
  });

  const assetsQuery = useQuery({
    queryKey: ["studio-assets", "character"],
    queryFn: () => api.listStudioAssets("character"),
    staleTime: 30_000,
  });

  const registerMut = useMutation({
    mutationFn: () =>
      api.registerFace({
        id: faceId.trim() || undefined,
        name: name.trim(),
        description: description.trim() || undefined,
        asset_id: assetId.trim() || undefined,
        overwrite,
        images: anchorUrls,
      }),
    onSuccess: (created) => {
      void qc.invalidateQueries({ queryKey: ["faces"] });
      showToast(`已注册双核人脸身份「${created.name}」(${created.id})`, "ok");
      setRegisterOpen(false);
      setFormError(null);
    },
    onError: (err) => {
      const msg = err instanceof Error ? err.message : String(err);
      setFormError(msg);
      showToast(`注册失败：${msg}`, "error");
    },
  });

  const deleteMut = useMutation({
    mutationFn: (id: string) => api.deleteFace(id),
    onSuccess: (_res, deletedId) => {
      void qc.invalidateQueries({ queryKey: ["faces"] });
      if (verifyTarget?.id === deletedId) {
        setVerifyTarget(null);
        setVerifyResult(null);
      }
      showToast(`已删除人脸身份「${deletedId}」`, "warn");
    },
    onError: (err) => {
      showToast(`删除失败：${err instanceof Error ? err.message : String(err)}`, "error");
    },
  });

  const verifyMut = useMutation({
    mutationFn: () => {
      if (!verifyTarget) throw new Error("请先选择要核验的人脸身份");
      const parsedThreshold = Number(threshold);
      return api.verifyFace({
        face_id: verifyTarget.id,
        image_url: probeUrl,
        threshold: Number.isFinite(parsedThreshold) ? parsedThreshold : 0.72,
        match_mode: matchMode,
      });
    },
    onSuccess: (res) => {
      setVerifyResult(res);
    },
    onError: (err) => {
      showToast(`人脸核验失败：${err instanceof Error ? err.message : String(err)}`, "error");
    },
  });

  const openRegister = () => {
    setFaceId("");
    setName("");
    setDescription("");
    setAssetId("");
    setOverwrite(false);
    setAnchorUrls([]);
    setFormError(null);
    setRegisterOpen(true);
  };

  const openUpdate = (rec: FaceIdentityRecord) => {
    setFaceId(rec.id);
    setName(rec.name);
    setDescription(rec.description ?? "");
    setAssetId(rec.asset_id ?? "");
    setOverwrite(true);
    setAnchorUrls(rec.anchor_urls ?? []);
    setFormError(null);
    setRegisterOpen(true);
  };

  const handleUploadAnchors = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploadingAnchor(true);
    setFormError(null);
    try {
      const next: string[] = [];
      const remaining = Math.max(0, 8 - anchorUrls.length);
      for (const file of Array.from(files).slice(0, remaining)) {
        const res = await api.uploadRefFile(file);
        next.push(res.url);
      }
      if (next.length > 0) {
        setAnchorUrls((prev) => [...prev, ...next].slice(0, 8));
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFormError(`上传锚点图失败：${msg}`);
    } finally {
      setUploadingAnchor(false);
    }
  };

  const handleUploadProbe = async (file: File | null) => {
    if (!file) return;
    setUploadingProbe(true);
    setVerifyResult(null);
    try {
      const res = await api.uploadRefFile(file);
      setProbeUrl(res.url);
    } catch (err) {
      showToast(`上传待测图失败：${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setUploadingProbe(false);
    }
  };

  const engineAvailable = facesQuery.data?.engine_available ?? true;
  const faces = (facesQuery.data?.data ?? []).filter((f) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      f.name.toLowerCase().includes(q) ||
      f.id.toLowerCase().includes(q) ||
      (f.description ?? "").toLowerCase().includes(q)
    );
  });

  const handleRegisterSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!name.trim()) {
      setFormError("请输入人脸身份名称");
      return;
    }
    if (anchorUrls.length === 0) {
      setFormError("请至少上传 1 张清晰单人锚点照片（建议 2–3 张不同光线角度）");
      return;
    }
    setFormError(null);
    registerMut.mutate();
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3">
        <div>
          <h1 className="flex items-center gap-2 text-sm font-semibold text-[var(--ink-primary)]">
            <ScanFace className="h-4 w-4 text-[var(--accent)]" />
            双核人脸资产库（LVFace-B ViT × glintr100 CNN）
          </h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            原生 C++17 ncnn 零显存跨架构人脸身份门禁，提供标准 OpenAPI{" "}
            <code className="font-mono-num text-[var(--accent)]">/v1/faces/*</code> 供本机与下游商拍系统复用。
          </p>
        </div>
        <button
          type="button"
          onClick={openRegister}
          disabled={!engineAvailable}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-45"
        >
          <Plus className="h-3.5 w-3.5" />
          注册人脸身份
        </button>
      </div>

      {!engineAvailable && (
        <div
          role="status"
          className="flex items-center gap-2 border-b border-[var(--border-hairline)] bg-[var(--warn)]/10 px-4 py-2 text-xs text-[var(--warn)]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>
            当前节点未加载双核人脸模型包（<code>models/face-dual-lvfaceb-glintr100-ncnn</code>），请确认模型文件就绪后重启服务。
          </span>
        </div>
      )}

      <search className="flex flex-wrap items-center gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/70 px-4 py-2">
        <div className="relative min-w-[240px] flex-1">
          <label htmlFor={searchInputId} className="sr-only">
            搜索人脸身份
          </label>
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
          <input
            id={searchInputId}
            name="face_search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索人脸名称、ID（如 studio_model_a）或备注…"
            autoCorrect="off"
            autoCapitalize="none"
            spellCheck={false}
            className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1.5 pl-8 pr-3 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
          />
        </div>
        <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
          共 {faces.length} 个身份 · CPU 0 MiB VRAM
        </span>
      </search>

      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {faces.length === 0 ? (
          <div className="mx-auto mt-12 flex max-w-md flex-col items-center gap-3 rounded-xl border border-dashed border-[var(--border-strong)] p-10 text-center">
            <ScanFace className="h-8 w-8 text-[var(--ink-muted)]" />
            <p className="text-sm font-semibold text-[var(--ink-primary)]">暂无人脸身份档案</p>
            <p className="text-xs text-[var(--ink-secondary)]">
              上传 2–3 张清晰单人特写注册标准锚点，即可通过{" "}
              <code className="font-mono-num">POST /v1/faces/verify</code> 自动校验每张生图的人脸一致性与画幅占比。
            </p>
            <button
              type="button"
              onClick={openRegister}
              disabled={!engineAvailable}
              className="rounded-md bg-[var(--accent)] px-3.5 py-1.5 text-xs font-medium text-white disabled:opacity-45"
            >
              注册第一个人脸身份
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {faces.map((f) => (
              <article
                key={f.id}
                className="group flex flex-col overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] transition-all hover:border-[var(--border-strong)]"
              >
                <div className="relative aspect-[4/3] overflow-hidden bg-[var(--bg-stage)]">
                  {f.thumbnail_url ? (
                    <SmartImage
                      src={resolveThumbUrl(f.thumbnail_url)}
                      fallbackSrc={resolveMediaUrl(f.thumbnail_url)}
                      alt={f.name}
                      className="h-full w-full object-cover object-top transition-transform duration-300 group-hover:scale-[1.02]"
                    />
                  ) : (
                    <div className="flex h-full items-center justify-center text-[var(--ink-muted)]">
                      <ScanFace className="h-8 w-8" />
                    </div>
                  )}
                  <span className="font-mono-num absolute left-2 top-2 rounded bg-black/75 px-2 py-0.5 text-[10px] font-medium text-white">
                    {f.anchor_count} 锚点
                  </span>
                  <div className="absolute right-2 top-2 flex gap-1">
                    {f.has_vit && (
                      <span className="font-mono-num rounded bg-[var(--accent)]/90 px-1.5 py-0.5 text-[10px] font-medium text-white">
                        ViT
                      </span>
                    )}
                    {f.has_cnn && (
                      <span className="font-mono-num rounded bg-emerald-600/90 px-1.5 py-0.5 text-[10px] font-medium text-white">
                        CNN
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex flex-1 flex-col justify-between gap-2.5 p-3">
                  <div className="space-y-1">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h2 className="truncate text-sm font-semibold text-[var(--ink-primary)]">{f.name}</h2>
                        <p className="font-mono-num truncate text-[11px] text-[var(--ink-muted)]">{f.id}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          if (confirm(`确认删除人脸身份「${f.name} (${f.id})」？`)) {
                            deleteMut.mutate(f.id);
                          }
                        }}
                        aria-label={`删除人脸身份 ${f.name}`}
                        className="rounded p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--danger)]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {f.description && (
                      <p className="line-clamp-2 text-xs text-[var(--ink-secondary)]">{f.description}</p>
                    )}

                    {(f.vit_anchor_consistency !== null || f.cnn_anchor_consistency !== null) && (
                      <div className="font-mono-num flex flex-wrap gap-1.5 pt-1 text-[10px]">
                        {f.vit_anchor_consistency !== null && (
                          <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[var(--ink-secondary)]">
                            ViT 锚点一致 {f.vit_anchor_consistency.toFixed(3)}
                          </span>
                        )}
                        {f.cnn_anchor_consistency !== null && (
                          <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[var(--ink-secondary)]">
                            CNN 锚点一致 {f.cnn_anchor_consistency.toFixed(3)}
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() => {
                        setVerifyTarget(f);
                        setVerifyResult(null);
                      }}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                    >
                      <ShieldCheck className="h-3.5 w-3.5" />
                      在线核验
                    </button>
                    <button
                      type="button"
                      onClick={() => openUpdate(f)}
                      className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
                    >
                      编辑
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>

      {/* Register / Update Face Identity Modal */}
      <ModalDialog
        open={registerOpen}
        onClose={() => setRegisterOpen(false)}
        title={overwrite ? "更新人脸身份锚点" : "注册双核人脸身份"}
        subtitle="上传 1–8 张清晰单人正面/半侧脸照片，自动提取 LVFace-B (ViT) + glintr100 (CNN) 双核向量质心"
        widthClass="w-[min(92vw,600px)]"
      >
        <form onSubmit={handleRegisterSubmit} className="space-y-4 p-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor={nameInputId} className="text-xs font-medium text-[var(--ink-primary)]">
                显示名称 <span aria-hidden="true">*</span>
              </label>
              <input
                id={nameInputId}
                name="name"
                type="text"
                required
                autoFocus
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="例如：主模特 A"
                className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              />
            </div>

            <div className="flex flex-col gap-1">
              <label htmlFor={faceIdInputId} className="text-xs font-medium text-[var(--ink-primary)]">
                唯一身份 ID（可选）
              </label>
              <input
                id={faceIdInputId}
                name="id"
                type="text"
                value={faceId}
                disabled={overwrite}
                onChange={(e) => setFaceId(e.target.value)}
                placeholder="如 studio_model_a（留空自动生成）"
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                className="font-mono-num rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)] disabled:opacity-60"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor={assetSelectId} className="text-xs font-medium text-[var(--ink-primary)]">
                关联角色资产卡（可选）
              </label>
              <select
                id={assetSelectId}
                name="asset_id"
                value={assetId}
                onChange={(e) => setAssetId(e.target.value)}
                className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              >
                <option value="">不关联</option>
                {(assetsQuery.data?.items ?? []).map((a) => (
                  <option key={a.id} value={a.id}>
                    @{a.name} ({a.id})
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label htmlFor={descInputId} className="text-xs font-medium text-[var(--ink-primary)]">
                备注说明
              </label>
              <input
                id={descInputId}
                name="description"
                type="text"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="例如：主模特 2026 秋冬商拍基准脸"
                className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
              />
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-[var(--ink-primary)]">
                锚点参考图（{anchorUrls.length}/8，每张须仅包含单人清晰正/侧脸）
              </span>
              <input
                ref={anchorInputRef}
                type="file"
                accept="image/*"
                multiple
                className="sr-only"
                onChange={(e) => {
                  void handleUploadAnchors(e.target.files);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                disabled={uploadingAnchor || anchorUrls.length >= 8}
                onClick={() => anchorInputRef.current?.click()}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--ink-primary)] hover:border-[var(--accent)] disabled:opacity-45"
              >
                <Upload className="h-3.5 w-3.5" />
                {uploadingAnchor ? "上传中…" : "上传锚点图"}
              </button>
            </div>

            {anchorUrls.length > 0 ? (
              <div className="grid grid-cols-4 gap-2">
                {anchorUrls.map((url, idx) => (
                  <div
                    key={`${url}-${idx}`}
                    className="relative aspect-square overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)]"
                  >
                    <img
                      src={resolveMediaUrl(url)}
                      alt={`锚点图 ${idx + 1}`}
                      className="h-full w-full object-cover object-top"
                    />
                    <button
                      type="button"
                      aria-label={`移除锚点图 ${idx + 1}`}
                      onClick={() => setAnchorUrls((prev) => prev.filter((_, i) => i !== idx))}
                      className="absolute right-1 top-1 rounded-full bg-black/70 p-0.5 text-white hover:bg-[var(--danger)]"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-[var(--border-strong)] p-6 text-center text-xs text-[var(--ink-muted)]">
                点击右上角「上传锚点图」添加 2–3 张不同光线角度的高清单人照
              </div>
            )}
          </div>

          {formError && (
            <div role="alert" className="rounded-lg border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-3 py-2 text-xs text-[var(--danger)]">
              {formError}
            </div>
          )}

          <div className="flex justify-end gap-2 border-t border-[var(--border-hairline)] pt-3">
            <button
              type="button"
              onClick={() => setRegisterOpen(false)}
              className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3.5 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={registerMut.isPending || uploadingAnchor}
              className="rounded-md bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-45"
            >
              {registerMut.isPending ? "双核提取中…" : overwrite ? "保存更新" : "提取并注册"}
            </button>
          </div>
        </form>
      </ModalDialog>

      {/* Interactive Dual-Core Face Verification Modal */}
      <ModalDialog
        open={Boolean(verifyTarget)}
        onClose={() => {
          setVerifyTarget(null);
          setVerifyResult(null);
        }}
        title={verifyTarget ? `双核人脸核验 · ${verifyTarget.name}` : "双核人脸核验"}
        subtitle={verifyTarget ? `身份 ID: ${verifyTarget.id} · 默认融合阈值 0.72（商拍严格线 0.76）` : undefined}
        widthClass="w-[min(92vw,680px)]"
      >
        <div className="space-y-4 p-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[var(--ink-primary)]">待核验图片</span>
                <input
                  ref={probeInputRef}
                  type="file"
                  accept="image/*"
                  className="sr-only"
                  onChange={(e) => {
                    void handleUploadProbe(e.target.files?.[0] ?? null);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  disabled={uploadingProbe}
                  onClick={() => probeInputRef.current?.click()}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--ink-primary)] hover:border-[var(--accent)]"
                >
                  <Upload className="h-3.5 w-3.5" />
                  {uploadingProbe ? "上传中…" : "选择图片"}
                </button>
              </div>
              <div className="flex aspect-[3/4] items-center justify-center overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-stage)]">
                {probeUrl ? (
                  <img
                    src={resolveMediaUrl(probeUrl)}
                    alt="待核验候选图"
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <span className="px-4 text-center text-xs text-[var(--ink-muted)]">
                    上传任意生成成片，实时检验 LVFace-B + glintr100 相似度与人脸占比
                  </span>
                )}
              </div>
            </div>

            <div className="flex flex-col justify-between gap-3">
              <div className="space-y-3">
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (probeUrl && !verifyMut.isPending) verifyMut.mutate();
                  }}
                  className="space-y-3"
                >
                  <div className="flex flex-col gap-1">
                    <label htmlFor={thresholdInputId} className="text-xs font-medium text-[var(--ink-primary)]">
                      融合通过阈值（Fused Threshold）
                    </label>
                    <input
                      id={thresholdInputId}
                      name="threshold"
                      type="text"
                      inputMode="decimal"
                      value={threshold}
                      onChange={(e) => setThreshold(e.target.value)}
                      className="font-mono-num rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--ink-primary)] outline-none focus-visible:border-[var(--accent)] focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40"
                    />
                  </div>

                  <fieldset className="space-y-1.5">
                    <legend className="text-xs font-medium text-[var(--ink-primary)]">
                      匹配策略（多发型/多角度锚点）
                    </legend>
                    <div className="grid grid-cols-1 gap-1.5">
                      {(
                        [
                          { value: "best", label: "智能最佳（推荐）", hint: "质心或任一锚点达标即通过" },
                          { value: "max_anchor", label: "任一锚点（Max-Anchor）", hint: "仅比对最匹配的单张实拍锚点" },
                          { value: "centroid", label: "质心平均（Centroid）", hint: "仅比对多锚点平均质心" },
                        ] as const
                      ).map((opt) => {
                        const radioId = `${matchModeName}-${opt.value}`;
                        return (
                          <div
                            key={opt.value}
                            className={`flex items-start gap-2 rounded-md border px-2.5 py-1.5 text-xs transition-colors ${
                              matchMode === opt.value
                                ? "border-[var(--accent)] bg-[var(--accent)]/10"
                                : "border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                            }`}
                          >
                            <input
                              id={radioId}
                              type="radio"
                              name={matchModeName}
                              value={opt.value}
                              checked={matchMode === opt.value}
                              onChange={() => setMatchMode(opt.value)}
                              className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
                            />
                            <label htmlFor={radioId} className="flex-1 cursor-pointer leading-snug">
                              <span className="font-medium text-[var(--ink-primary)]">{opt.label}</span>
                              <span className="block text-[10px] text-[var(--ink-muted)]">{opt.hint}</span>
                            </label>
                          </div>
                        );
                      })}
                    </div>
                  </fieldset>

                  <button
                    type="submit"
                    disabled={!probeUrl || verifyMut.isPending}
                    className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-45"
                  >
                    <ShieldCheck className="h-4 w-4" />
                    {verifyMut.isPending ? "双核推理中…" : "运行双核门禁核验"}
                  </button>
                </form>

                {verifyResult && (
                  <div
                    role="status"
                    aria-live="polite"
                    className={`space-y-2.5 rounded-xl border p-3 ${
                      verifyResult.passed
                        ? "border-emerald-500/40 bg-emerald-500/10"
                        : "border-[var(--danger)]/40 bg-[var(--danger)]/10"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span
                        className={`inline-flex items-center gap-1.5 text-xs font-semibold ${
                          verifyResult.passed ? "text-emerald-400" : "text-[var(--danger)]"
                        }`}
                      >
                        {verifyResult.passed ? (
                          <CheckCircle2 className="h-4 w-4" />
                        ) : (
                          <XCircle className="h-4 w-4" />
                        )}
                        {verifyResult.passed ? "门禁通过（PASS）" : "门禁拦截（REJECT）"}
                      </span>
                      <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                        {verifyResult.matched_via && verifyResult.matched_via !== "none"
                          ? `${verifyResult.matched_via} · `
                          : ""}
                        {Math.round(verifyResult.timings_ms.totalMs)} ms
                      </span>
                    </div>

                    {verifyResult.best_match && (
                      <dl className="font-mono-num grid grid-cols-2 gap-1.5 text-[11px]">
                        <div className="rounded bg-[var(--bg-panel)]/80 px-2 py-1">
                          <dt className="text-[10px] text-[var(--ink-muted)]">Fused 有效融合分</dt>
                          <dd className="text-sm font-semibold text-[var(--ink-primary)]">
                            {verifyResult.best_match.fused.toFixed(4)}
                          </dd>
                        </div>
                        <div className="rounded bg-[var(--bg-panel)]/80 px-2 py-1">
                          <dt className="text-[10px] text-[var(--ink-muted)]">
                            最佳单锚点
                            {verifyResult.best_match.best_anchor_index !== null
                              ? ` (#${verifyResult.best_match.best_anchor_index + 1})`
                              : ""}
                          </dt>
                          <dd className="text-sm font-semibold text-[var(--ink-primary)]">
                            {verifyResult.best_match.best_anchor_fused?.toFixed(4) ?? "—"}
                          </dd>
                        </div>
                        <div className="rounded bg-[var(--bg-panel)]/80 px-2 py-1">
                          <dt className="text-[10px] text-[var(--ink-muted)]">LVFace-B (ViT)</dt>
                          <dd className="font-medium text-[var(--ink-primary)]">
                            {verifyResult.best_match.vit_centroid?.toFixed(4) ?? "—"}
                            {verifyResult.best_match.best_anchor_vit !== null
                              ? ` / ${verifyResult.best_match.best_anchor_vit.toFixed(3)}`
                              : ""}
                          </dd>
                        </div>
                        <div className="rounded bg-[var(--bg-panel)]/80 px-2 py-1">
                          <dt className="text-[10px] text-[var(--ink-muted)]">glintr100 (CNN)</dt>
                          <dd className="font-medium text-[var(--ink-primary)]">
                            {verifyResult.best_match.cnn_centroid?.toFixed(4) ?? "—"}
                            {verifyResult.best_match.best_anchor_cnn !== null
                              ? ` / ${verifyResult.best_match.best_anchor_cnn.toFixed(3)}`
                              : ""}
                          </dd>
                        </div>
                        <div className="col-span-2 flex items-center justify-between rounded bg-[var(--bg-panel)]/80 px-2 py-1">
                          <dt className="text-[10px] text-[var(--ink-muted)]">人脸画幅占比</dt>
                          <dd className="font-semibold text-[var(--ink-primary)]">
                            {(verifyResult.best_match.face_height_ratio * 100).toFixed(1)}%
                          </dd>
                        </div>
                      </dl>
                    )}

                    {verifyResult.fail_reasons.length > 0 && (
                      <ul className="space-y-1 text-[11px] text-[var(--danger)]">
                        {verifyResult.fail_reasons.map((r) => (
                          <li key={r}>• {r}</li>
                        ))}
                      </ul>
                    )}
                    {verifyResult.warnings.length > 0 && (
                      <ul className="space-y-1 text-[11px] text-[var(--warn)]">
                        {verifyResult.warnings.map((w) => (
                          <li key={w}>⚠ {w}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>

              <div className="text-[11px] text-[var(--ink-muted)]">
                检出人脸数：{verifyResult ? verifyResult.face_count : "—"} · 架构：SCRFD-10G + LVFace-B + glintr100
              </div>
            </div>
          </div>
        </div>
      </ModalDialog>
    </div>
  );
}
