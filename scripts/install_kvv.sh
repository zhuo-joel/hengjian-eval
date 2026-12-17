#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVV_DIR="${KVV_REPOSITORY:-${PROJECT_ROOT}/third_party/Kimi-Vendor-Verifier}"
KVV_REPO_URL="https://github.com/MoonshotAI/Kimi-Vendor-Verifier.git"
KVV_CHECKOUT_COMMIT="${KVV_CHECKOUT_COMMIT-28399351e21dfb5ed94d509c7fb1874b1fea7d20}"
KVV_SKIP_DEPENDENCIES="${KVV_SKIP_DEPENDENCIES:-0}"

if [ "${KVV_SKIP_DEPENDENCIES}" != "1" ] && ! command -v uv >/dev/null 2>&1; then
  echo "错误：未找到 uv。请先安装 https://docs.astral.sh/uv/" >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  echo "错误：未找到 git。" >&2
  exit 1
fi
if ! git lfs version >/dev/null 2>&1; then
  echo "错误：未找到 Git LFS。KVV 的 BEAM、ToolCall 等基准数据需要 Git LFS。" >&2
  echo "请先安装：https://git-lfs.com/ ，然后重新执行本脚本。" >&2
  exit 1
fi

if [ ! -d "${KVV_DIR}/.git" ]; then
  mkdir -p "$(dirname "${KVV_DIR}")"
  if [ -e "${KVV_DIR}" ]; then
    echo "错误：${KVV_DIR} 已存在但不是 KVV Git 仓库。" >&2
    exit 1
  fi
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 "${KVV_REPO_URL}" "${KVV_DIR}"
  current_commit="$(git -C "${KVV_DIR}" rev-parse HEAD)"
  if [ -n "${KVV_CHECKOUT_COMMIT}" ] && [ "${current_commit}" != "${KVV_CHECKOUT_COMMIT}" ]; then
    git -C "${KVV_DIR}" fetch --depth 1 origin "${KVV_CHECKOUT_COMMIT}"
    GIT_LFS_SKIP_SMUDGE=1 git -C "${KVV_DIR}" checkout --detach "${KVV_CHECKOUT_COMMIT}"
  fi
fi

echo "KVV 仓库：${KVV_DIR}"
echo "KVV 提交：$(git -C "${KVV_DIR}" rev-parse HEAD)"
git -C "${KVV_DIR}" lfs install --local
git -C "${KVV_DIR}" lfs pull

lfs_count=0
lfs_missing=0
while IFS= read -r lfs_file; do
  [ -z "${lfs_file}" ] && continue
  lfs_count=$((lfs_count + 1))
  lfs_path="${KVV_DIR}/${lfs_file}"
  if [ ! -f "${lfs_path}" ]; then
    echo "错误：LFS 数据文件不存在：${lfs_file}" >&2
    lfs_missing=1
    continue
  fi
  first_line=""
  IFS= read -r first_line < "${lfs_path}" || true
  if [ "${first_line}" = "version https://git-lfs.github.com/spec/v1" ]; then
    echo "错误：LFS 数据仍是指针文件：${lfs_file}" >&2
    lfs_missing=1
  fi
done < <(git -C "${KVV_DIR}" lfs ls-files --name-only)
if [ "${lfs_count}" -eq 0 ]; then
  echo "错误：未在官方 KVV 仓库中识别到 LFS 数据，请检查仓库版本。" >&2
  exit 1
fi
if [ "${lfs_missing}" -ne 0 ]; then
  echo "错误：基准数据未完整实体化。请检查网络后重新执行本脚本。" >&2
  exit 1
fi
echo "Git LFS 数据已就绪：${lfs_count} 个文件。"

if [ "${KVV_SKIP_DEPENDENCIES}" = "1" ]; then
  echo "KVV 仓库与基准数据已就绪；按要求跳过 Python 依赖安装。"
else
  uv --directory "${KVV_DIR}" sync
  uv --directory "${KVV_DIR}" pip install -e .
  echo "KVV 依赖与基准数据已就绪。"
fi
echo "本脚本不会启动基准或产生模型调用费用。"
