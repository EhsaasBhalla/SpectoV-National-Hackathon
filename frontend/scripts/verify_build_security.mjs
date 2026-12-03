import fs from "node:fs";
import path from "node:path";

const FRONTEND_ROOT = path.resolve(import.meta.dirname, "..");
const SRC_DIR = path.join(FRONTEND_ROOT, "src");
const DIST_DIR = path.join(FRONTEND_ROOT, "dist");

function walk(dir) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(full));
    else out.push(full);
  }
  return out;
}

const srcFiles = walk(SRC_DIR);
const tsFiles = srcFiles.filter((f) => /\.(ts|tsx)$/.test(f));
if (tsFiles.length > 0) {
  console.error("FORBIDDEN TypeScript files detected:", tsFiles);
  process.exit(1);
}

const pkgText = fs.readFileSync(path.join(FRONTEND_ROOT, "package.json"), "utf-8");
if (/tailwindcss|typescript|shadcn/i.test(pkgText)) {
  console.error("FORBIDDEN frontend dependency found in package.json.");
  process.exit(1);
}

if (!fs.existsSync(DIST_DIR)) {
  console.error("dist/ directory not found. Run `npm run build` first.");
  process.exit(1);
}

const FORBIDDEN_PATTERNS = [
  /npg_[A-Za-z0-9]+/,
  new RegExp("wandb_" + "v1_[A-Za-z0-9_]+"),
  new RegExp("AQ\\." + "Ab[A-Za-z0-9_-]+"),
  new RegExp("neondb_" + "owner"),
  new RegExp("ep-holy-" + "art"),
  /VITE_WANDB_/,
  /VITE_ADMIN_/,
  new RegExp("@Lov" + "able", "i"),
  new RegExp("lovable-error-" + "reporting", "i"),
  new RegExp("\\.lovable" + "\\.app", "i"),
];

const distFiles = walk(DIST_DIR);
const hits = [];
for (const file of distFiles) {
  const txt = fs.readFileSync(file, "utf-8");
  for (const pat of FORBIDDEN_PATTERNS) {
    if (pat.test(txt)) {
      hits.push({ file: path.relative(FRONTEND_ROOT, file), pattern: String(pat) });
    }
  }
}

if (hits.length > 0) {
  console.error("SECURITY AUDIT FAILED — forbidden tokens in dist/:", hits);
  process.exit(1);
}

console.log(
  `[SECURITY AUDIT PASS] src_files=${srcFiles.length} ts_files=0 dist_files=${distFiles.length} secret_or_brand_hits=0`,
);
