#!/usr/bin/env python3
"""GraphRAG runner with profile support.

Usage:
    python run.py --profile cloud index
    python run.py --profile cloud query "What is the main message?"
    python run.py --profile local query "Who is Tiny Tim?"
"""
import sys
import os
import subprocess
from pathlib import Path


def get_profile_info(profile_name: str):
    """获取配置方案信息."""
    profiles = {
        "cloud": {
            "name": "Cloud (OpenAI)",
            "description": "OpenAI LLM + OpenAI Embedding + Milvus GPU (Fastest)",
            "settings_file": "settings.cloud.yaml",
        },
        "local": {
            "name": "Local (LM Studio)",
            "description": "Local LLM + Local Embedding + Milvus GPU (Private)",
            "settings_file": "settings.local.yaml",
        },
    }

    if profile_name not in profiles:
        raise ValueError(f"Invalid profile: {profile_name}. Must be 'cloud' or 'local'")

    return profiles[profile_name]


def run_command(command: list, profile_name: str):
    """运行命令."""
    print(f"\n{'=' * 80}")
    print(f"Running: {' '.join(command)}")
    print('=' * 80)

    result = subprocess.run(command, env=os.environ.copy())
    return result.returncode


def index_with_profile(profile_name: str, args: list):
    """使用指定配置运行索引."""
    profile_info = get_profile_info(profile_name)
    settings_file = Path(profile_info["settings_file"])

    if not settings_file.exists():
        print(f"[ERROR] Settings file not found: {settings_file}")
        return 1

    print(f"[{profile_info['name']}] Building index...")
    print(f"Settings: {settings_file}")

    command = [
        "uv", "run", "graphrag", "index",
        "--root", ".",
        "--config", str(settings_file),
    ] + args

    return run_command(command, profile_name)


def query_with_profile(profile_name: str, query: str, args: list):
    """使用指定配置运行查询."""
    profile_info = get_profile_info(profile_name)
    settings_file = Path(profile_info["settings_file"])

    if not settings_file.exists():
        print(f"[ERROR] Settings file not found: {settings_file}")
        return 1

    print(f"[{profile_info['name']}] Query: {query}")
    print(f"Settings: {settings_file}")

    command = [
        "uv", "run", "graphrag", "query",
        query,
        "--config", str(settings_file),
    ] + args

    return run_command(command, profile_name)


def print_usage():
    """打印使用说明."""
    print("""
GraphRAG 配置方案运行器

用法:
    python run.py --profile <cloud|local> <命令> [参数...]

命令:
    index                    构建索引
    query "<问题>"           运行查询
    benchmark                运行性能基准测试

示例:
    # 使用 cloud 配置索引
    python run.py --profile cloud index

    # 使用 local 配置查询
    python run.py --profile local query "Tiny Tim 是谁？"

    # 全局搜索
    python run.py --profile cloud query "救赎主题" --method global

    # 运行基准测试
    python run.py --profile local benchmark

配置方案:
    cloud  - OpenAI LLM + OpenAI Embedding + Milvus GPU（最快）
    local  - Local LLM + Local Embedding + Milvus GPU（私有、免费）

环境变量:
    设置 GRAPHRAG_PROFILE 避免每次指定 --profile：
    export GRAPHRAG_PROFILE=cloud   # Linux/Mac
    set GRAPHRAG_PROFILE=cloud      # Windows

默认配置: cloud
    """)


def main():
    """主入口."""
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)

    # 解析参数
    if len(sys.argv) >= 2 and sys.argv[1] == "--profile":
        if len(sys.argv) < 4:
            print_usage()
            sys.exit(1)
        profile_name = sys.argv[2]
        command_args = sys.argv[3:]
    else:
        profile_name = os.getenv("GRAPHRAG_PROFILE", "cloud")
        command_args = sys.argv[1:]

    try:
        profile_info = get_profile_info(profile_name)

        print(f"\n{'=' * 80}")
        print(f"GraphRAG 配置方案: {profile_info['name']}")
        print(f"说明: {profile_info['description']}")
        print('=' * 80)

        # 执行命令
        if not command_args:
            print("[ERROR] 未指定命令")
            print_usage()
            sys.exit(1)

        command = command_args[0]
        args = command_args[1:]

        if command == "index":
            sys.exit(index_with_profile(profile_name, args))
        elif command == "query":
            if not args:
                print("[ERROR] 查询需要问题参数")
                print("用法: python run.py --profile <cloud|local> query \"<问题>\"")
                sys.exit(1)
            query = args[0]
            query_args = args[1:]
            sys.exit(query_with_profile(profile_name, query, query_args))
        elif command == "benchmark":
            # 运行基准测试脚本
            benchmark_script = Path(__file__).parent / "benchmark_performance.py"
            result = subprocess.run([sys.executable, str(benchmark_script)])
            sys.exit(result.returncode)
        else:
            print(f"[ERROR] 未知命令: {command}")
            print_usage()
            sys.exit(1)

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
