export interface DiffSegment {
  kind: "same" | "add" | "del";
  text: string;
}

/**
 * Computes a clean token/clause-level diff for CJK + Latin prompts (inspired by forge-neo-remi prompt-editor/diff.ts).
 */
export function diffPromptClauses(before: string, after: string): DiffSegment[] {
  const splitTokens = (s: string): string[] =>
    s
      .split(/([，。、；！？,.;!?\n]+)/)
      .map((t) => t)
      .filter((t) => t.length > 0);

  const a = splitTokens(before.trim());
  const b = splitTokens(after.trim());
  const n = a.length;
  const m = b.length;
  if (n === 0 && m === 0) return [];
  if (n === 0) return [{ kind: "add", text: after }];
  if (m === 0) return [{ kind: "del", text: before }];

  // Standard LCS table on clauses (typically < 60 tokens, runs in < 0.2ms)
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const raw: DiffSegment[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      raw.push({ kind: "same", text: a[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      raw.push({ kind: "del", text: a[i] });
      i++;
    } else {
      raw.push({ kind: "add", text: b[j] });
      j++;
    }
  }
  while (i < n) raw.push({ kind: "del", text: a[i++] });
  while (j < m) raw.push({ kind: "add", text: b[j++] });

  const merged: DiffSegment[] = [];
  for (const seg of raw) {
    const last = merged[merged.length - 1];
    if (last && last.kind === seg.kind) {
      last.text += seg.text;
    } else {
      merged.push({ ...seg });
    }
  }
  return merged;
}

export interface PromptLintIssue {
  kind: "bracket" | "ref";
  message: string;
}

/**
 * Checks unmatched brackets (`()`, `{}`, `<>`) and invalid ref tag indexes (inspired by A1111 prompt-bracket-checker).
 */
export function lintPromptSyntax(prompt: string, refCount: number): PromptLintIssue[] {
  const issues: PromptLintIssue[] = [];
  const pairs: Array<[string, string]> = [
    ["(", ")"],
    ["{", "}"],
    ["<", ">"],
  ];
  for (const [open, close] of pairs) {
    let depth = 0;
    for (const ch of prompt) {
      if (ch === open) depth++;
      else if (ch === close) depth--;
      if (depth < 0) break;
    }
    if (depth !== 0) {
      issues.push({ kind: "bracket", message: `检测到未闭合的 ${open}${close} 符号` });
    }
  }

  const refMatches = [...prompt.matchAll(/<image(\d+)>|<Picture\s+(\d+)>|<ref_image_(\d+)>/gi)];
  for (const m of refMatches) {
    const num = m[1] ? Number(m[1]) : m[2] ? Number(m[2]) : Number(m[3]) + 1;
    if (num > refCount) {
      issues.push({
        kind: "ref",
        message: `提示词引用了第 ${num} 张参考图，但当前仅挂载 ${refCount} 张`,
      });
      break;
    }
  }
  return issues;
}

/**
 * Estimates approximate token count & returns Qwen/FLUX golden-zone length status (180..340 chars optimal).
 */
export function estimatePromptMetrics(prompt: string): {
  chars: number;
  estTokens: number;
  zone: "short" | "sweet" | "long";
  zoneLabel: string;
} {
  const trimmed = prompt.trim();
  const chars = trimmed.length;
  const cjk = (trimmed.match(/[\u4e00-\u9fff]/g) ?? []).length;
  const nonCjk = chars - cjk;
  const estTokens = Math.round(cjk * 1.15 + nonCjk / 4);
  if (chars === 0) return { chars: 0, estTokens: 0, zone: "short", zoneLabel: "待输入" };
  if (chars < 40) return { chars, estTokens, zone: "short", zoneLabel: "偏简短（可用 AI 润色丰富细节）" };
  if (chars <= 380) return { chars, estTokens, zone: "sweet", zoneLabel: "黄金密度区间" };
  return { chars, estTokens, zone: "long", zoneLabel: "偏长（注意防主体稀释）" };
}

export const PROMPT_STYLE_CHIPS: Array<{ label: string; snippet: string }> = [
  { label: "胶片人像", snippet: "自然散射光，哑光真实肤质可见细微毛孔，轻微胶片颗粒，中近景人像摄影" },
  { label: "瑞士平面", snippet: "瑞士国际现代主义平面设计，严谨网格排版，高对比无衬线字体，哑光棉纸印刷质感" },
  { label: "蓝晒工艺", snippet: "Cyanotype 蓝晒工艺摄影版画，深普鲁士蓝显影与纯白手工留白肌理，粗纹水彩纸边缘" },
  { label: "孔版印刷", snippet: "Risograph 双色孔版印刷插画，钴蓝与暖姜黄大豆油墨细腻网点与轻微套印错位质感" },
  { label: "立体剪纸", snippet: "多层手裁立体纸雕 Cut Paper 艺术，柔和侧光投射细腻纸缘阴影，低饱和艺术卡纸肌理" },
  { label: "商业棚拍", snippet: "影棚柔和轮廓光，干净层次过渡，高精度材质微观纹理，商业广告主视觉" },
  { label: "国风电影", snippet: "青黛与暖金电影色调，细腻织锦与素纱质感，富有层次的留白构图" },
  { label: "赛璐璐动画", snippet: "2D 日系手绘赛璐璐动画风格，清晰干练线条，通透平涂赛璐璐光影" },
];
