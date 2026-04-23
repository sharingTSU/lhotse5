#!/usr/bin/env python3
"""
批量音频处理演示程序
- 健壮的错误处理：单个文件失败不中断整个流程
- 记录不同错误类型
- 生成 errors.json 报告
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lhotse import (
    AudioLoadingError,
    ErrorCollector,
    ErrorType,
    Recording,
    RecordingSet,
    classify_error,
    suppress_audio_loading_errors,
)
from lhotse.audio import CorruptedFileError, DurationTooShortError, UnsupportedFormatError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MIN_DURATION_THRESHOLD = 0.5

SUPPORTED_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".opus",
    ".sph",
    ".ogg",
    ".m4a",
    ".aac",
}


def is_supported_format(file_path: Path) -> bool:
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def check_audio_file(file_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """
    检查单个音频文件，尝试加载并验证。
    
    返回: (成功与否, 结果字典)
    """
    result = {
        "file_path": str(file_path),
        "file_name": file_path.name,
        "file_size": file_path.stat().st_size if file_path.exists() else 0,
    }

    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if not is_supported_format(file_path):
        raise UnsupportedFormatError(
            f"不支持的文件格式: {file_path.suffix}. "
            f"支持的格式: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    try:
        recording = Recording.from_file(str(file_path))
    except AudioLoadingError as e:
        error_msg = str(e).lower()
        if "corrupt" in error_msg or "truncated" in error_msg or "invalid" in error_msg:
            raise CorruptedFileError(f"文件可能已损坏: {e}") from e
        raise

    result["recording_id"] = recording.id
    result["sampling_rate"] = recording.sampling_rate
    result["num_samples"] = recording.num_samples
    result["duration"] = recording.duration
    result["num_channels"] = recording.num_channels

    if recording.duration < MIN_DURATION_THRESHOLD:
        raise DurationTooShortError(
            f"音频时长过短: {recording.duration:.3f}秒, "
            f"最小要求: {MIN_DURATION_THRESHOLD}秒"
        )

    try:
        audio = recording.load_audio()
        result["audio_shape"] = list(audio.shape)
        result["audio_dtype"] = str(audio.dtype)
    except Exception as e:
        raise AudioLoadingError(f"加载音频数据失败: {e}") from e

    return True, result


def process_audio_files(
    audio_dir: Path,
    pattern: str = "*",
    error_output: str = "errors.json",
    include_traceback: bool = True,
) -> Dict[str, Any]:
    """
    批量处理音频文件。
    
    Args:
        audio_dir: 音频文件目录
        pattern: 文件匹配模式
        error_output: 错误报告输出路径
        include_traceback: 是否在错误报告中包含堆栈跟踪
    
    Returns:
        处理结果统计
    """
    error_collector = ErrorCollector()
    success_results: List[Dict[str, Any]] = []
    skipped_files: List[str] = []

    audio_files = sorted(audio_dir.rglob(pattern))
    audio_files = [f for f in audio_files if f.is_file()]

    logger.info(f"找到 {len(audio_files)} 个文件待处理")

    for idx, file_path in enumerate(audio_files, 1):
        logger.info(f"处理 [{idx}/{len(audio_files)}]: {file_path.name}")

        try:
            success, result = check_audio_file(file_path)
            if success:
                success_results.append(result)
                logger.info(f"  ✓ 成功: {result['duration']:.2f}秒, {result['num_channels']}通道")
        except Exception as e:
            error_type = classify_error(e)
            error_msg = str(e)

            logger.warning(f"  ✗ 失败 [{error_type}]: {error_msg}")

            error_collector.record(
                error_type=error_type,
                file_path=str(file_path),
                message=error_msg,
                exc_info=e,
                additional_info={
                    "file_index": idx,
                    "total_files": len(audio_files),
                },
            )

    stats = {
        "total_files": len(audio_files),
        "successful": len(success_results),
        "failed": len(error_collector),
        "error_summary": error_collector.get_summary(),
        "success_files": [r["file_name"] for r in success_results],
    }

    if error_collector:
        logger.info(f"\n写入错误报告到: {error_output}")
        error_collector.to_json(error_output, include_traceback=include_traceback)
    else:
        logger.info("\n所有文件处理成功，无错误")

    success_output = Path(error_output).parent / "success_results.json"
    with open(success_output, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": stats,
                "results": success_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    logger.info(f"成功结果已保存到: {success_output}")

    return stats


def process_with_recording_set(
    audio_dir: Path,
    pattern: str = "*.wav",
    error_output: str = "errors_recording_set.json",
) -> Dict[str, Any]:
    """
    使用 RecordingSet.from_dir 进行批量处理的演示。
    注意：此方法目前不会捕获单个文件错误，会在第一个失败处中断。
    """
    error_collector = ErrorCollector()

    logger.info(f"尝试使用 RecordingSet.from_dir 处理目录: {audio_dir}")

    try:
        recordings = RecordingSet.from_dir(
            path=str(audio_dir),
            pattern=pattern,
            num_jobs=1,
        )
        logger.info(f"成功加载 {len(recordings)} 个录音")

        for recording in recordings:
            try:
                with suppress_audio_loading_errors():
                    audio = recording.load_audio()
                    logger.info(f"  ✓ {recording.id}: {audio.shape}")
            except Exception as e:
                error_type = classify_error(e)
                error_collector.record(
                    error_type=error_type,
                    file_path=str(recording.sources[0].source),
                    message=str(e),
                    exc_info=e,
                )

    except Exception as e:
        error_type = classify_error(e)
        error_collector.record(
            error_type=error_type,
            file_path=str(audio_dir),
            message=f"RecordingSet.from_dir 失败: {e}",
            exc_info=e,
        )
        logger.error(f"RecordingSet.from_dir 失败: {e}")

    if error_collector:
        error_collector.to_json(error_output)

    return error_collector.get_summary()


def main():
    parser = argparse.ArgumentParser(
        description="批量音频处理演示程序 - 健壮的错误处理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理 test_audio 目录中的所有音频文件
  python batch_audio_processing.py --audio-dir test_audio
  
  # 只处理 wav 文件
  python batch_audio_processing.py --audio-dir test_audio --pattern "*.wav"
  
  # 自定义错误输出路径
  python batch_audio_processing.py --audio-dir test_audio --error-output my_errors.json
        """,
    )

    parser.add_argument(
        "--audio-dir",
        type=str,
        default="test_audio",
        help="音频文件目录 (默认: test_audio)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*",
        help="文件匹配模式 (默认: *, 即所有文件)",
    )
    parser.add_argument(
        "--error-output",
        type=str,
        default="errors.json",
        help="错误报告输出路径 (默认: errors.json)",
    )
    parser.add_argument(
        "--no-traceback",
        action="store_true",
        help="不在错误报告中包含堆栈跟踪",
    )
    parser.add_argument(
        "--use-recording-set",
        action="store_true",
        help="使用 RecordingSet.from_dir 方式处理 (注意: 此方式可能在第一个错误处中断)",
    )

    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)

    if not audio_dir.exists():
        logger.error(f"目录不存在: {audio_dir}")
        logger.info(f"请确保目录存在并包含音频文件，或使用 --audio-dir 指定正确路径")
        sys.exit(1)

    if not audio_dir.is_dir():
        logger.error(f"路径不是目录: {audio_dir}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("批量音频处理演示程序")
    logger.info("=" * 60)
    logger.info(f"音频目录: {audio_dir}")
    logger.info(f"文件模式: {args.pattern}")
    logger.info(f"错误输出: {args.error_output}")
    logger.info(f"最小时长阈值: {MIN_DURATION_THRESHOLD}秒")
    logger.info(f"支持的格式: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    logger.info("=" * 60)

    if args.use_recording_set:
        stats = process_with_recording_set(
            audio_dir=audio_dir,
            pattern=args.pattern,
            error_output=args.error_output,
        )
    else:
        stats = process_audio_files(
            audio_dir=audio_dir,
            pattern=args.pattern,
            error_output=args.error_output,
            include_traceback=not args.no_traceback,
        )

    logger.info("\n" + "=" * 60)
    logger.info("处理完成统计")
    logger.info("=" * 60)
    logger.info(f"总文件数: {stats['total_files']}")
    logger.info(f"成功: {stats['successful']}")
    logger.info(f"失败: {stats['failed']}")

    if stats["error_summary"]["error_counts"]:
        logger.info("\n错误类型统计:")
        for error_type, count in stats["error_summary"]["error_counts"].items():
            logger.info(f"  - {error_type}: {count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
