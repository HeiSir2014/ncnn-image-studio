import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { HistoryStore } from "./history";

const tmpDirs: string[] = [];

function createTestStore(): HistoryStore {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ncnn-studio-v2-test-"));
  tmpDirs.push(dir);
  return new HistoryStore(path.join(dir, "test.sqlite"), path.join(dir, "static"));
}

afterEach(() => {
  while (tmpDirs.length > 0) {
    const d = tmpDirs.pop()!;
    fs.rmSync(d, { recursive: true, force: true });
  }
});

describe("HistoryStore v2 (Recipes, Boards, Lineage)", () => {
  test("creates, updates, lists and deletes Recipes", () => {
    const store = createTestStore();
    const created = store.saveRecipe({
      name: "清透胶片人像",
      description: "Qwen 2.1 + Lenovo LoRA + KSR 2x",
      model: "qwen-image-2.1-turbo",
      prompt: "自然光人像",
      size: "864x1152",
      steps: 8,
      loraPath: "lenovo.safetensors",
      loraScale: 0.85,
      srScale: 2,
      srCreativity: 4,
    });

    expect(created.name).toBe("清透胶片人像");
    expect(created.loraPath).toBe("lenovo.safetensors");
    expect(created.srScale).toBe(2);

    const list = store.listRecipes();
    expect(list.length).toBe(1);
    expect(list[0].id).toBe(created.id);

    expect(store.deleteRecipe(created.id)).toBe(true);
    expect(store.listRecipes().length).toBe(0);
  });

  test("manages Boards and filters history by boardId / lora / favorite", () => {
    const store = createTestStore();
    const g1 = store.startJob({
      source: "studio",
      model: "qwen-image-2.1-turbo",
      backend: "c_api",
      prompt: "测试图 A",
      width: 1024,
      height: 1024,
      batch: 1,
      loraPath: "lenovo.safetensors",
      loraScale: 0.85,
      refCount: 0,
    });
    const g2 = store.startJob({
      source: "studio",
      model: "flux3-klein",
      backend: "c_api",
      prompt: "测试图 B",
      width: 1024,
      height: 1024,
      batch: 1,
      refCount: 0,
    });
    const board = store.createBoard("人像精选", "#4F6EF7");
    expect(store.addToBoard(board.id, g1)).toBe(true);

    const boards = store.listBoards();
    expect(boards.length).toBe(1);
    expect(boards[0].itemCount).toBe(1);

    const inBoard = store.list(20, 0, undefined, { boardId: board.id });
    expect(inBoard.map((x) => x.id)).toEqual([g1]);
    expect(inBoard[0].boardIds).toEqual([board.id]);

    const withLora = store.list(20, 0, undefined, { lora: "lenovo.safetensors" });
    expect(withLora.map((x) => x.id)).toEqual([g1]);

    store.toggleFavorite(g2);
    const favs = store.list(20, 0, undefined, { favorite: true });
    expect(favs.map((x) => x.id)).toEqual([g2]);

    expect(store.removeFromBoard(board.id, g1)).toBe(true);
    expect(store.listBoards()[0].itemCount).toBe(0);
    expect(store.deleteBoard(board.id)).toBe(true);
  });

  test("tracks multi-step Lineage (Original -> Edit -> Upscale)", () => {
    const store = createTestStore();
    const rootId = store.startJob({
      source: "studio",
      model: "qwen-image-2.1-turbo",
      backend: "c_api",
      prompt: "原图",
      width: 1024,
      height: 1024,
      batch: 1,
      refCount: 0,
    });
    const editId = store.startJob({
      parentId: rootId,
      source: "studio",
      model: "qwen-image-2.1-turbo",
      backend: "c_api",
      prompt: "局部编辑",
      width: 1024,
      height: 1024,
      batch: 1,
      refCount: 1,
    });
    const srId = store.startJob({
      parentId: editId,
      source: "upscale",
      model: "kandinsky-sr-2b",
      backend: "kandinsky-sr",
      prompt: "[超分 ×2] 局部编辑",
      width: 2048,
      height: 2048,
      batch: 1,
      refCount: 1,
    });

    const fromMid = store.getLineage(editId);
    expect(fromMid.ancestors.map((a) => a.id)).toEqual([rootId]);
    expect(fromMid.current?.id).toBe(editId);
    expect(fromMid.descendants.map((d) => d.id)).toEqual([srId]);

    const fromLeaf = store.getLineage(srId);
    expect(fromLeaf.ancestors.map((a) => a.id)).toEqual([rootId, editId]);
    expect(fromLeaf.descendants.length).toBe(0);
  });

  test("creates, filters, updates and deletes Studio Assets and Projects", () => {
    const store = createTestStore();
    const charAsset = store.saveStudioAsset({
      name: "林清霜",
      kind: "character",
      description: "汉服女主角主锚点",
      imageUrl: "/files/refs/ref-char.png",
      voiceId: "vivian",
      promptSnippet: "黑长直发、淡雅青色宋制汉服少女",
      tags: ["女主", "汉服"],
    });
    const sceneAsset = store.saveStudioAsset({
      name: "江南雨巷",
      kind: "scene",
      imageUrl: "/files/refs/ref-scene.png",
    });

    expect(store.listStudioAssets().length).toBe(2);
    expect(store.listStudioAssets("character").map((a) => a.name)).toEqual(["林清霜"]);
    expect(store.listStudioAssets(undefined, "汉服").map((a) => a.name)).toEqual(["林清霜"]);
    expect(store.getStudioAsset(charAsset.id)?.voiceId).toBe("vivian");

    // Partial upsert preserves existing name/imageUrl/tags while updating voiceId
    const patchedAsset = store.saveStudioAsset({ id: charAsset.id, voiceId: "serena" });
    expect(patchedAsset.name).toBe("林清霜");
    expect(patchedAsset.imageUrl).toBe("/files/refs/ref-char.png");
    expect(patchedAsset.voiceId).toBe("serena");
    expect(patchedAsset.tags).toEqual(["女主", "汉服"]);

    const proj = store.saveProject({
      name: "江南烟雨 60s 短剧",
      series: "江南古风第一季",
      aspectRatio: "16:9",
      shots: [
        {
          id: "shot-1",
          title: "镜头 1 · 撑伞入画",
          prompt: "@林清霜 在 @江南雨巷 撑油纸伞回眸",
          durationSec: 5.2,
          assetIds: [charAsset.id, sceneAsset.id],
          voiceId: "vivian",
          dialogue: "江南的雨，总是落得这样轻。",
          status: "draft",
        },
      ],
    });
    expect(proj.shots.length).toBe(1);
    expect(proj.series).toBe("江南古风第一季");
    expect(store.getProject(proj.id)?.name).toBe("江南烟雨 60s 短剧");
    expect(store.listProjects("江南古风第一季").map((p) => p.id)).toEqual([proj.id]);
    expect(store.listProjects("不存在的剧集").length).toBe(0);
    expect(store.listProjects()[0].id).toBe(proj.id);

    expect(store.deleteStudioAsset(sceneAsset.id)).toBe(true);
    expect(store.deleteProject(proj.id)).toBe(true);
  });

  test("persists and merges LoRA user overrides (cover, scale, notes, trigger words)", () => {
    const store = createTestStore();
    const saved = store.saveLoraOverride({
      loraId: "lenovo.safetensors",
      coverUrl: "/files/sample-lenovo.png",
      customScale: 0.85,
      notes: "人像清透质感首选",
      triggerWords: ["photorealistic", "natural skin"],
    });
    expect(saved.loraId).toBe("lenovo.safetensors");
    expect(saved.coverUrl).toBe("/files/sample-lenovo.png");
    expect(saved.customScale).toBe(0.85);
    expect(saved.triggerWords).toEqual(["photorealistic", "natural skin"]);

    // Partial update should preserve coverUrl and triggerWords
    const updated = store.saveLoraOverride({
      loraId: "lenovo.safetensors",
      notes: "人像清透质感首选（已实测）",
    });
    expect(updated.coverUrl).toBe("/files/sample-lenovo.png");
    expect(updated.notes).toBe("人像清透质感首选（已实测）");
    expect(updated.triggerWords).toEqual(["photorealistic", "natural skin"]);

    const listed = store.listLoraOverrides();
    expect(listed.length).toBe(1);
    expect(listed[0].loraId).toBe("lenovo.safetensors");
  });
});
