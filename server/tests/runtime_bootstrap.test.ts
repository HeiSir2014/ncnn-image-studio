import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, test } from "bun:test";
import {
  bootstrapRuntimeCli,
  isCompiledBinary,
  loadEnvFileIfExists,
  parseRuntimeCliArgs,
} from "../src/config";

describe("Standalone compiled runtime CLI & .env.worker bootstrap", () => {
  test("detects bunfs virtual paths as compiled binaries and normal filesystem paths as scripts", () => {
    expect(isCompiledBinary("/$bunfs/root")).toBe(true);
    expect(isCompiledBinary("B:\\~BUN\\root")).toBe(true);
    expect(isCompiledBinary("/Users/dev/project/server/src")).toBe(false);
  });

  test("parses --role, --env, --root, --help, and --version flags cleanly", () => {
    expect(parseRuntimeCliArgs(["--role", "worker", "--env", "/tmp/.env.worker", "--root", "/srv/studio"])).toEqual({
      role: "worker",
      envFile: "/tmp/.env.worker",
      rootDir: "/srv/studio",
      showHelp: false,
      showVersion: false,
    });
    expect(parseRuntimeCliArgs(["-v"]).showVersion).toBe(true);
    expect(parseRuntimeCliArgs(["-h"]).showHelp).toBe(true);
  });

  test("loads .env.worker cleanly without overwriting pre-existing process.env values", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ncnn-env-boot-"));
    const prevTestA = process.env.QI_TEST_BOOT_A;
    const prevTestB = process.env.QI_TEST_BOOT_B;
    const prevRole = process.env.QI_ROLE;
    const prevRoot = process.env.QI_ROOT_DIR;
    try {
      const envFile = path.join(tmpDir, ".env.worker");
      fs.writeFileSync(
        envFile,
        [
          "# Worker env sample",
          "QI_TEST_BOOT_A=from-file",
          'QI_TEST_BOOT_B="quoted value"',
        ].join("\n"),
        "utf8"
      );

      process.env.QI_TEST_BOOT_A = "from-process-env";
      delete process.env.QI_TEST_BOOT_B;

      expect(loadEnvFileIfExists(envFile)).toBe(true);
      expect(process.env.QI_TEST_BOOT_A).toBe("from-process-env");
      expect(process.env.QI_TEST_BOOT_B).toBe("quoted value");

      const res = bootstrapRuntimeCli(["--role", "worker", "--env", envFile, "--root", tmpDir]);
      expect(res.exitCode).toBeUndefined();
      expect(res.loadedEnvPath).toBe(envFile);
      expect(process.env.QI_ROLE).toBe("worker");
      expect(process.env.QI_ROOT_DIR).toBe(path.resolve(tmpDir));
    } finally {
      if (prevTestA === undefined) delete process.env.QI_TEST_BOOT_A;
      else process.env.QI_TEST_BOOT_A = prevTestA;
      if (prevTestB === undefined) delete process.env.QI_TEST_BOOT_B;
      else process.env.QI_TEST_BOOT_B = prevTestB;
      if (prevRole === undefined) delete process.env.QI_ROLE;
      else process.env.QI_ROLE = prevRole;
      if (prevRoot === undefined) delete process.env.QI_ROOT_DIR;
      else process.env.QI_ROOT_DIR = prevRoot;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
