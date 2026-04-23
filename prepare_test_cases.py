#!/usr/bin/env python3
"""
准备音频测试用例脚本
创建3类异常文件：
1. 损坏文件：截断的 MP3 文件
2. 不支持格式：.raw 或 .aac
3. 时长异常：长度 < 0.5 秒的空文件

环境要求：
- Python 3.9+
- ffmpeg (用于音频转换)
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_command(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    """运行 shell 命令"""
    logger.debug(f"运行命令: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            check=check,
            capture_output=True,
            text=True,
        )
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"命令失败: {e}")
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")
        raise


def check_ffmpeg() -> bool:
    """检查 ffmpeg 是否可用"""
    try:
        run_command(["ffmpeg", "-version"])
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def create_corrupted_file(
    source_file: Path,
    output_dir: Path,
    truncate_ratio: float = 0.3,
) -> Path:
    """
    创建损坏文件：截断 MP3/WAV 文件
    
    方法：只复制文件的前一部分，模拟截断/损坏的音频文件
    """
    if not source_file.exists():
        raise FileNotFoundError(f"源文件不存在: {source_file}")

    output_dir.mkdir(parents=True, exist_ok=True)

    file_size = source_file.stat().st_size
    truncated_size = int(file_size * truncate_ratio)

    output_file = output_dir / f"corrupted_{source_file.name}"

    with open(source_file, "rb") as src:
        with open(output_file, "wb") as dst:
            dst.write(src.read(truncated_size))

    logger.info(
        f"创建损坏文件: {output_file} "
        f"(原始大小: {file_size} -> 截断后: {truncated_size})"
    )
    return output_file


def create_unsupported_format_file(
    source_file: Path,
    output_dir: Path,
    target_format: str = "aac",
) -> Path:
    """
    创建不支持格式的文件
    
    使用 ffmpeg 转换为 .aac 或 .raw 格式
    """
    if not source_file.exists():
        raise FileNotFoundError(f"源文件不存在: {source_file}")

    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"unsupported_{source_file.stem}.{target_format}"

    if target_format == "raw":
        cmd = [
            "ffmpeg",
            "-i",
            str(source_file),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            str(output_file),
            "-y",
        ]
    else:
        cmd = [
            "ffmpeg",
            "-i",
            str(source_file),
            "-c:a",
            "aac",
            str(output_file),
            "-y",
        ]

    run_command(cmd)
    logger.info(f"创建不支持格式文件: {output_file}")
    return output_file


def create_short_duration_file(
    output_dir: Path,
    duration: float = 0.2,
    sampling_rate: int = 16000,
    file_name: Optional[str] = None,
) -> Path:
    """
    创建时长短于阈值的音频文件
    
    默认创建 0.2 秒的音频（小于 0.5 秒阈值）
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if file_name is None:
        file_name = f"short_{duration:.1f}s.wav"

    output_file = output_dir / file_name

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_file = Path(tmpdir) / "temp.raw"

        num_samples = int(duration * sampling_rate)
        audio_data = np.zeros((num_samples,), dtype=np.int16)
        audio_data.tofile(raw_file)

        cmd = [
            "ffmpeg",
            "-f",
            "s16le",
            "-ar",
            str(sampling_rate),
            "-ac",
            "1",
            "-i",
            str(raw_file),
            str(output_file),
            "-y",
        ]
        run_command(cmd)

    logger.info(f"创建短时长文件: {output_file} (时长: {duration}秒)")
    return output_file


def create_silent_file(
    output_dir: Path,
    duration: float = 1.0,
    sampling_rate: int = 16000,
    file_name: Optional[str] = None,
) -> Path:
    """
    创建静音音频文件（用于测试 NonPositiveEnergyError）
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if file_name is None:
        file_name = f"silent_{duration:.1f}s.wav"

    output_file = output_dir / file_name

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_file = Path(tmpdir) / "temp.raw"

        num_samples = int(duration * sampling_rate)
        audio_data = np.zeros((num_samples,), dtype=np.int16)
        audio_data.tofile(raw_file)

        cmd = [
            "ffmpeg",
            "-f",
            "s16le",
            "-ar",
            str(sampling_rate),
            "-ac",
            "1",
            "-i",
            str(raw_file),
            str(output_file),
            "-y",
        ]
        run_command(cmd)

    logger.info(f"创建静音文件: {output_file}")
    return output_file


def copy_normal_files(
    source_dir: Path,
    output_dir: Path,
    patterns: List[str] = ["*.wav", "*.mp3", "*.opus", "*.flac"],
) -> List[Path]:
    """
    复制正常音频文件到测试目录
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    copied_files = []
    for pattern in patterns:
        for src_file in source_dir.rglob(pattern):
            if src_file.is_file():
                dst_file = output_dir / src_file.name
                if not dst_file.exists():
                    shutil.copy2(src_file, dst_file)
                    copied_files.append(dst_file)
                    logger.info(f"复制正常文件: {dst_file}")

    return copied_files


def prepare_test_cases(
    source_dir: Path,
    output_dir: Path,
    include_normal: bool = True,
    include_corrupted: bool = True,
    include_unsupported: bool = True,
    include_short: bool = True,
    include_silent: bool = True,
) -> dict:
    """
    准备所有测试用例
    """
    logger.info("=" * 60)
    logger.info("准备音频测试用例")
    logger.info("=" * 60)
    logger.info(f"源目录: {source_dir}")
    logger.info(f"输出目录: {output_dir}")

    if not check_ffmpeg():
        logger.error("ffmpeg 不可用，无法进行音频转换")
        sys.exit(1)

    result = {
        "normal_files": [],
        "corrupted_files": [],
        "unsupported_files": [],
        "short_files": [],
        "silent_files": [],
    }

    normal_dir = output_dir / "normal"
    corrupted_dir = output_dir / "corrupted"
    unsupported_dir = output_dir / "unsupported"
    short_dir = output_dir / "short_duration"
    silent_dir = output_dir / "silent"

    if include_normal and source_dir.exists():
        logger.info("\n[1/5] 复制正常音频文件...")
        result["normal_files"] = copy_normal_files(source_dir, normal_dir)

    if include_corrupted:
        logger.info("\n[2/5] 创建损坏文件...")
        sample_files = list(source_dir.rglob("*.mp3")) + list(source_dir.rglob("*.wav"))
        if sample_files:
            for sample in sample_files[:2]:
                corrupted = create_corrupted_file(sample, corrupted_dir, truncate_ratio=0.3)
                result["corrupted_files"].append(corrupted)

                corrupted50 = create_corrupted_file(sample, corrupted_dir, truncate_ratio=0.5)
                result["corrupted_files"].append(corrupted50)

    if include_unsupported:
        logger.info("\n[3/5] 创建不支持格式文件...")
        sample_files = list(source_dir.rglob("*.wav")) + list(source_dir.rglob("*.mp3"))
        if sample_files:
            for sample in sample_files[:2]:
                aac_file = create_unsupported_format_file(sample, unsupported_dir, "aac")
                result["unsupported_files"].append(aac_file)

                raw_file = create_unsupported_format_file(sample, unsupported_dir, "raw")
                result["unsupported_files"].append(raw_file)

    if include_short:
        logger.info("\n[4/5] 创建短时长文件...")
        for duration in [0.1, 0.2, 0.4]:
            short_file = create_short_duration_file(
                short_dir,
                duration=duration,
                file_name=f"short_{duration:.1f}s.wav",
            )
            result["short_files"].append(short_file)

    if include_silent:
        logger.info("\n[5/5] 创建静音文件...")
        for duration in [1.0, 2.0]:
            silent_file = create_silent_file(
                silent_dir,
                duration=duration,
                file_name=f"silent_{duration:.1f}s.wav",
            )
            result["silent_files"].append(silent_file)

    logger.info("\n" + "=" * 60)
    logger.info("测试用例准备完成")
    logger.info("=" * 60)
    logger.info(f"正常文件: {len(result['normal_files'])} 个")
    logger.info(f"损坏文件: {len(result['corrupted_files'])} 个")
    logger.info(f"不支持格式: {len(result['unsupported_files'])} 个")
    logger.info(f"短时长文件: {len(result['short_files'])} 个")
    logger.info(f"静音文件: {len(result['silent_files'])} 个")

    manifest = output_dir / "test_manifest.json"
    import json

    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": {k: len(v) for k, v in result.items()},
                "files": {
                    k: [str(p) for p in v]
                    for k, v in result.items()
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    logger.info(f"\n测试清单已保存到: {manifest}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="准备音频测试用例脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认设置准备测试用例
  python prepare_test_cases.py --source-dir test/fixtures --output-dir test_audio
  
  # 只准备特定类型的测试用例
  python prepare_test_cases.py --source-dir test/fixtures --output-dir test_audio --no-normal --no-silent
        """,
    )

    parser.add_argument(
        "--source-dir",
        type=str,
        default="lhotse5/test/fixtures",
        help="源音频文件目录 (默认: lhotse5/test/fixtures)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="test_audio",
        help="输出测试目录 (默认: test_audio)",
    )
    parser.add_argument(
        "--no-normal",
        action="store_true",
        help="不复制正常文件",
    )
    parser.add_argument(
        "--no-corrupted",
        action="store_true",
        help="不创建损坏文件",
    )
    parser.add_argument(
        "--no-unsupported",
        action="store_true",
        help="不创建不支持格式文件",
    )
    parser.add_argument(
        "--no-short",
        action="store_true",
        help="不创建短时长文件",
    )
    parser.add_argument(
        "--no-silent",
        action="store_true",
        help="不创建静音文件",
    )

    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)

    if not source_dir.exists():
        logger.error(f"源目录不存在: {source_dir}")
        sys.exit(1)

    prepare_test_cases(
        source_dir=source_dir,
        output_dir=output_dir,
        include_normal=not args.no_normal,
        include_corrupted=not args.no_corrupted,
        include_unsupported=not args.no_unsupported,
        include_short=not args.no_short,
        include_silent=not args.no_silent,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
