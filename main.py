from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import AppConfig, MultimodalGeminiClient
from modules.curator import curate_photos, curate_videos
from modules.director import build_edit_plan
from modules.photo_processor import process_and_export_photos
from modules.prefilter import run_prefilter
from modules.video_renderer import render_and_verify_video


console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Photo & Video Highlight Editing Agent (MVP Demo)"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Input directory containing raw photos and/or videos",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="output",
        help="Output directory for curated photos, highlight clips, and final_video.mp4",
    )
    parser.add_argument(
        "--bgm",
        type=str,
        default=None,
        help="Optional path to background music (.mp3/.wav). Auto-synthesizes rhythmic BGM if omitted.",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default="",
        help="Optional theme/style hint, e.g. '周末海边旅行回忆，温馨轻快'",
    )
    parser.add_argument(
        "--ratio",
        choices=["9:16", "16:9", "1:1"],
        default="9:16",
        help="Target video aspect ratio (default: 9:16)",
    )
    parser.add_argument(
        "--max-photos",
        type=int,
        default=8,
        help="Maximum number of highlight photos to select (default: 8)",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=6,
        help="Maximum number of highlight video clips to extract (default: 6)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Gemini model override (e.g. gemini-2.5-flash, gemini-3-flash)",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep intermediate .work cache directory for inspection",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()

    input_dir = Path(args.input).resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        console.print(f"[bold red]Error:[/bold red] Input folder not found: {input_dir}")
        return 1

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / ".work"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    bgm_path = Path(args.bgm).resolve() if args.bgm else None

    config = AppConfig.from_env(
        aspect_ratio=args.ratio,
        model_override=args.model,
        max_photos=args.max_photos,
        max_clips=args.max_clips,
    )
    llm = MultimodalGeminiClient(config)

    console.print(
        Panel.fit(
            f"[bold cyan]AI 图影混剪智能 Agent (MVP Demo)[/bold cyan]\n"
            f"输入目录: [yellow]{input_dir}[/yellow]\n"
            f"输出目录: [green]{output_dir}[/green]\n"
            f"目标画幅: [magenta]{config.aspect_ratio} ({config.target_resolution[0]}x{config.target_resolution[1]})[/magenta] | "
            f"默认模型: [cyan]{llm.active_model}[/cyan]",
            border_style="cyan",
        )
    )

    # Step 1: Local Pre-Filter & Shot Segmentation
    console.print("\n[bold]Step 1/5[/bold] 本地初筛（EXIF校正 / 模糊过滤 / 连拍去重 / 视频分镜抽帧）...")
    photo_cands, video_cands = run_prefilter(input_dir, work_dir, config)
    total_shots = sum(len(v.video_shots) for v in video_cands)
    console.print(
        f"  -> 候选精选照片: [bold green]{len(photo_cands)}[/bold green] 张 | "
        f"候选视频: [bold green]{len(video_cands)}[/bold green] 段（共切分 [cyan]{total_shots}[/cyan] 个有效分镜）"
    )
    if not photo_cands and not video_cands:
        console.print("[bold red]未在输入目录中找到有效图片或视频文件！[/bold red]")
        return 1

    # Step 2: Gemini VLM Curation
    console.print("\n[bold]Step 2/5[/bold] Gemini 多模态审美选片与视频高光定位...")
    curated_photos = curate_photos(photo_cands, llm, config, user_prompt=args.prompt)
    curated_clips = curate_videos(video_cands, llm, config, user_prompt=args.prompt)
    kept_photos = [p for p in curated_photos if p.keep]
    console.print(
        f"  -> 入选高光照片: [bold green]{len(kept_photos)}[/bold green] 张 | "
        f"提取高光视频片段: [bold green]{len(curated_clips)}[/bold green] 段 "
        f"(实际调用模型: [cyan]{llm.active_model}[/cyan])"
    )

    # Step 3: Beat-Synced Narrative Director
    console.print("\n[bold]Step 3/5[/bold] 导演叙事编排与音乐鼓点卡点对齐...")
    plan = build_edit_plan(
        curated_photos=curated_photos,
        curated_clips=curated_clips,
        llm=llm,
        config=config,
        work_dir=work_dir,
        user_prompt=args.prompt,
        bgm_path=bgm_path,
    )
    console.print(
        f"  -> 成片标题: [bold yellow]《{plan.theme_title}》[/bold yellow] | "
        f"BGM 节奏: [cyan]{plan.bpm} BPM[/cyan] | 时间线镜头数: [green]{len(plan.timeline)}[/green]"
    )

    # Step 4: Curated Photo Polish & Aspect Framing
    console.print("\n[bold]Step 4/5[/bold] 导出精选高光照片与自适应画幅卡片...")
    plan = process_and_export_photos(plan, output_dir, work_dir)
    console.print(f"  -> 已输出精选照片至: [green]{output_dir / 'photos'}[/green]")

    # Step 5: FFmpeg Hybrid Video Rendering & OpenFilm-Style 'Look' Verification
    console.print("\n[bold]Step 5/5[/bold] FFmpeg 运镜混剪合成与九宫格抽帧质检 (Look Loop)...")
    plan = render_and_verify_video(plan, output_dir, work_dir, config, llm)

    plan_json_path = output_dir / "edit_plan.json"
    plan_json_path.write_text(
        plan.model_dump_json(indent=2), encoding="utf-8"
    )

    if not args.keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)

    # Display summary table
    table = Table(title=f"时间线编排明细 — 《{plan.theme_title}》", show_lines=True)
    table.add_column("#", justify="right", style="cyan")
    table.add_column("类型", style="magenta")
    table.add_column("素材源 / 区间", style="white")
    table.add_column("时长", justify="right", style="green")
    table.add_column("运镜 / 转场", style="yellow")
    table.add_column("评分", justify="right", style="bold green")
    table.add_column("AI 画面描述", style="white")

    for item in plan.timeline:
        src_name = Path(item.source_path).name
        rng = (
            f"{src_name}"
            if item.item_type == "photo"
            else f"{src_name} [{item.in_sec:.1f}s-{item.out_sec:.1f}s]"
        )
        table.add_row(
            str(item.index + 1),
            "PHOTO" if item.item_type == "photo" else "VIDEO",
            rng,
            f"{item.duration:.2f}s",
            f"{item.motion_effect} / {item.transition}",
            f"{item.score:.1f}",
            item.caption,
        )
    console.print("\n", table)

    elapsed = time.time() - t0
    ver_summary = plan.verification.summary if plan.verification else "N/A"
    console.print(
        Panel.fit(
            f"[bold green]剪辑完成！总耗时 {elapsed:.1f}s[/bold green]\n"
            f"• 精选照片目录: [underline]{output_dir / 'photos'}[/underline]\n"
            f"• 精选视频切片: [underline]{output_dir / 'clips'}[/underline]\n"
            f"• 混剪最终成片: [bold yellow underline]{plan.final_video_path}[/bold yellow underline]\n"
            f"• 抽帧质检九宫格: [underline]{output_dir / 'look_contact_sheet.jpg'}[/underline]\n"
            f"• Look 自检结论: [cyan]{ver_summary}[/cyan]",
            border_style="green",
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
