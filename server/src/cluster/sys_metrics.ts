import fs from "node:fs";
import os from "node:os";

export interface SystemMetricsSnapshot {
  cpuUsagePct?: number;
  cpuCores: number;
  loadAvg1m?: number;
  ramTotalMb: number;
  ramUsedMb: number;
  processRssMb: number;
  diskTotalGb?: number;
  diskUsedGb?: number;
  diskFreeGb?: number;
  uptimeSec: number;
}

interface CpuTickTotals {
  idle: number;
  total: number;
}

function readCpuTotals(): CpuTickTotals {
  const cpus = os.cpus();
  let idle = 0;
  let total = 0;
  for (const c of cpus) {
    idle += c.times.idle;
    total += c.times.user + c.times.nice + c.times.sys + c.times.idle + c.times.irq;
  }
  return { idle, total };
}

export class SystemMetricsSampler {
  private readonly diskPath: string;
  private readonly startedAt = Date.now();
  private prevCpu: CpuTickTotals = readCpuTotals();
  private lastCpuPct: number | undefined;
  private diskCache: { totalGb?: number; usedGb?: number; freeGb?: number; ts: number } = { ts: 0 };

  constructor(diskPath: string) {
    this.diskPath = diskPath;
  }

  sample(): SystemMetricsSnapshot {
    const cur = readCpuTotals();
    const dTotal = cur.total - this.prevCpu.total;
    const dIdle = cur.idle - this.prevCpu.idle;
    if (dTotal > 0) {
      this.lastCpuPct = Math.max(0, Math.min(100, Math.round(((dTotal - dIdle) / dTotal) * 1000) / 10));
      this.prevCpu = cur;
    }

    const totalMem = os.totalmem();
    const freeMem = os.freemem();
    const ramTotalMb = Math.round(totalMem / (1024 * 1024));
    const ramUsedMb = Math.max(0, Math.round((totalMem - freeMem) / (1024 * 1024)));
    const processRssMb = Math.round(process.memoryUsage().rss / (1024 * 1024));

    const now = Date.now();
    if (now - this.diskCache.ts >= 30_000) {
      try {
        const target = fs.existsSync(this.diskPath) ? this.diskPath : process.cwd();
        const st = fs.statfsSync(target);
        const totalBytes = Number(st.bsize) * Number(st.blocks);
        const availBytes = Number(st.bsize) * Number(st.bavail);
        if (totalBytes > 0) {
          const totalGb = Math.round((totalBytes / 1_073_741_824) * 10) / 10;
          const freeGb = Math.round((availBytes / 1_073_741_824) * 10) / 10;
          const usedGb = Math.max(0, Math.round((totalGb - freeGb) * 10) / 10);
          this.diskCache = { totalGb, usedGb, freeGb, ts: now };
        }
      } catch {
        this.diskCache.ts = now;
      }
    }

    const load1 = process.platform !== "win32" ? Math.round((os.loadavg()[0] ?? 0) * 100) / 100 : undefined;

    return {
      cpuUsagePct: this.lastCpuPct,
      cpuCores: os.cpus().length || 1,
      loadAvg1m: load1,
      ramTotalMb,
      ramUsedMb,
      processRssMb,
      diskTotalGb: this.diskCache.totalGb,
      diskUsedGb: this.diskCache.usedGb,
      diskFreeGb: this.diskCache.freeGb,
      uptimeSec: Math.max(0, Math.floor((now - this.startedAt) / 1000)),
    };
  }
}
