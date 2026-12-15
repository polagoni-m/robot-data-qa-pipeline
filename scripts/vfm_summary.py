"""Collect the VFM result files into results/vfm/SUMMARY.md (the README tables are copied from it)."""

from __future__ import annotations

from pathlib import Path

from rdqa.utils import read_json

R = Path(__file__).resolve().parents[1] / "results" / "vfm"


def f(x, n=3):
    return "n/a" if x is None else f"{x:.{n}f}"


def det_table(lines: list[str]) -> None:
    gate = read_json(R / "gate" / "gate_det.json") if (R / "gate" / "gate_det.json").exists() else {"candidates": {}}
    lines += ["## Detectors on the 119 eval frames (AP@0.5, P12 evaluator)", "",
              "| model | labels | trainable params | train s | best epoch | mAP@0.5 | car | pedestrian | cyclist | gate |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    if gate.get("baseline"):
        b = gate["baseline"]
        pc = b["per_class_recorded"]
        lines.append(f"| YOLOv8n COCO zero-shot (P12 baseline) | none | 0 | - | - | {f(b['map50_recorded'])} "
                     f"(recomputed {f(b.get('map50_recomputed'))}) | {f(pc['car']['ap50'])} | "
                     f"{f(pc['pedestrian']['ap50'])} | {f(pc['cyclist']['ap50'])} | baseline |")
    for p in sorted((R / "det").glob("*.json")):
        if p.name.startswith("summary"):
            continue
        d = read_json(p)
        pc = d["test"]["per_class"]
        g = gate["candidates"].get(d["name"], {}).get("decision", "not gated")
        lines.append(f"| {d['name']} ({d['backbone'].split('/')[-1]}) | {d['label_set']} | {d['params']['trainable']:,} | "
                     f"{d['train_seconds']} | {d['best_epoch']} | {f(d['test']['map50'])} | {f(pc['car']['ap50'])} | "
                     f"{f(pc['pedestrian']['ap50'])} | {f(pc['cyclist']['ap50'])} | {g} |")
    lines.append("")
    for name, c in gate["candidates"].items():
        lines.append(f"- gate {name}: {c['decision']}; " + "; ".join(c["final"]["reasons"]))
    lines.append("")


def sam_table(lines: list[str]) -> None:
    p = R / "sam" / "sam_decoder_ft.json"
    if not p.exists():
        return
    s = read_json(p)
    lines += ["## SAM mask decoder (SlimSAM-50), mean mask IoU vs LiDAR-derived reference masks", "",
              f"Trainable {s['params']['trainable']:,} of {s['params']['total']:,} parameters; "
              f"train frames {s['frames']['train']}, val {s['frames']['val']}, test {s['frames']['test']}; "
              f"best epoch {s['best_epoch']}, train {s['train_seconds']} s, embeddings {s['embed_seconds']} s.", "",
              "| split | prompt | objects | zero-shot mIoU | fine-tuned mIoU | zero-shot IoU>=0.75 | fine-tuned IoU>=0.75 |",
              "|---|---|---|---|---|---|---|"]
    for split in ("val", "test"):
        for pr in ("tight", "cuboid"):
            a, b = s["zero_shot"][split][pr], s["fine_tuned"][split][pr]
            lines.append(f"| {split} | {pr} | {a['objects']} | {f(a['mean_iou'])} | {f(b['mean_iou'])} | "
                         f"{f(a['share_iou_ge_0.75'])} | {f(b['share_iou_ge_0.75'])} |")
    lines.append("")
    g = R / "gate" / "gate_sam.json"
    if g.exists():
        gs = read_json(g)
        lines.append(f"- gate: {gs['decision']}; " + "; ".join(gs["final"]["reasons"]))
        lines.append(f"- ONNX decoder parity: max |logit diff| {gs['parity']['mask_logits_max_abs']:.2e}, "
                     f"binary mask pixel disagreement {gs['parity']['binary_mask_pixel_disagreement']:.2e}")
    lines.append("")


def serve_tables(lines: list[str]) -> None:
    for prov in ("cuda", "cpu"):
        p = R / "serve" / f"bench_{prov}.json"
        if not p.exists():
            continue
        b = read_json(p)
        lines += [f"## Serving, ONNX Runtime {prov.upper()} ({b.get('gpu') if prov == 'cuda' else b['cpu']}, "
                  f"providers {b['providers']}, {b['intra_op_threads']} intra-op threads)", ""]
        if "model" in b:
            lines += ["| batch | p50 ms / call | p95 ms / call | ms / image (p50) | images/s |", "|---|---|---|---|---|"]
            for r in b["model"]:
                lines.append(f"| {r['batch']} | {r['p50_ms']} | {r['p95_ms']} | {r['ms_per_image_p50']} | "
                             f"{r['images_per_s']} |")
            lines.append("")
        if "service" in b:
            lines += ["| FastAPI max_batch | clients | requests | p50 ms | p95 ms | images/s | mean server batch |",
                      "|---|---|---|---|---|---|---|"]
            for r in b["service"]:
                lines.append(f"| {r['max_batch']} | {r['concurrency']} | {r['requests']} | {r['p50_ms']} | {r['p95_ms']} | "
                             f"{r['images_per_s']} | {r['mean_server_batch']} |")
            lines.append("")


def ros_tables(lines: list[str]) -> None:
    p = R / "ros2" / "cpp_parity.json"
    if p.exists():
        c = read_json(p)
        lines += ["## C++ ONNX Runtime (CPU) vs PyTorch", "",
                  f"{c['images']} eval frames: max |heat diff| {c['heat_max_abs']:.2e}, max |box diff| "
                  f"{c['boxes_max_abs']:.2e} px, allclose(1e-3, 1e-3) {c['pass']}; {c['intra_op_threads']} threads.", "",
                  "| batch | p50 ms / call | p95 ms / call | images/s |", "|---|---|---|---|"]
        for r in c["latency"]:
            lines.append(f"| {r['batch']} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['images_per_s']:.2f} |")
        lines.append("")
    p = R / "ros2" / "node_eval.json"
    if p.exists():
        n = read_json(p)
        st = n["node_stats"]
        lines += ["## ROS 2 node on the 119 eval frames", "",
                  f"- mAP@0.5 from the node's Detection2DArray output {f(n['map50_cpp_node'], 4)} vs Python ONNX Runtime "
                  f"{f(n['map50_python_onnxruntime'], 4)}; identical detection lists on "
                  f"{n['frames_with_identical_detection_list']}/{n['frames']} frames, max box diff "
                  f"{n['max_abs_box_diff_px']} px, max score diff {n['max_abs_score_diff']}",
                  f"- node callback (preprocess + inference + postprocess + publish): p50 {st['callback_ms_p50']:.1f} ms, "
                  f"p95 {st['callback_ms_p95']:.1f} ms; inference p50 {st['infer_ms_p50']:.1f} ms "
                  f"({n['intra_op_threads']} threads)",
                  f"- round trip publish -> detections received: p50 {n['round_trip_ms_p50']} ms, "
                  f"p95 {n['round_trip_ms_p95']} ms", ""]


def main() -> None:
    lines = ["# VFM extension results (generated by scripts/vfm_summary.py)", ""]
    det_table(lines)
    sam_table(lines)
    serve_tables(lines)
    ros_tables(lines)
    (R / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
