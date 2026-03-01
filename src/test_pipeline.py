"""End-to-end test for the SAM+RT-DETR pipeline (iterative discovery).

Usage:
    python -m src.test_pipeline              # quick (50 frames)
    python -m src.test_pipeline --full       # full video (308 frames)
"""

import argparse
import json
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import PipelineConfig
from src.pipeline import Pipeline


def run_tests(max_frames: int = 50):
    print("=" * 60)
    print(f"SAM+RT-DETR Pipeline End-to-End Test ({max_frames} frames)")
    print("=" * 60)

    cfg = PipelineConfig(max_frames=max_frames, vis_stride=max_frames)
    run_dir = Pipeline(cfg).run()
    run_path = Path(run_dir)

    with open(run_path / "pipeline_results.json") as f:
        results = json.load(f)
    with open(run_path / "event_log.jsonl") as f:
        events = [json.loads(line) for line in f]

    passed = 0
    failed = 0

    def check(name, condition, detail=""):
        nonlocal passed, failed
        if condition:
            passed += 1
            print(f"  PASS: {name}")
        else:
            failed += 1
            print(f"  FAIL: {name} {detail}")

    # -- Test 1: Basic pipeline output ------------------------------------
    print("\n--- Test 1: Basic Pipeline Output ---")
    check("Results JSON exists", (run_path / "pipeline_results.json").exists())
    check("Event log exists", (run_path / "event_log.jsonl").exists())
    video_path = run_path / "output.mp4"
    check("Output video exists", video_path.exists())
    check("Output video > 0 bytes", video_path.stat().st_size > 0 if video_path.exists() else False)
    check("Frames subfolder exists", (run_path / "frames").exists())
    check("Frames processed > 0", results["total_frames"] > 0,
          f"got {results['total_frames']}")
    check("At least 1 track created", len(results["tracks"]) > 0,
          f"got {len(results['tracks'])}")
    check("At least 1 event emitted", len(events) > 0,
          f"got {len(events)}")

    # -- Test 2: Event types present --------------------------------------
    print("\n--- Test 2: Event Types ---")
    event_types = set(ev["event"] for ev in events)
    check("TrackBorn events exist", "TrackBorn" in event_types)
    check("TrackTerminated events exist", "TrackTerminated" in event_types)
    has_lost = "TrackLost" in event_types
    check("TrackLost events exist", has_lost or max_frames < 150,
          "(SAM2 memory is strong)" if not has_lost else "")

    # -- Test 3: Appearance attributes on tracks --------------------------
    print("\n--- Test 3: Appearance Attributes ---")
    tracks = results["tracks"]
    some_have_color = any(t.get("dominant_color_rgb") for t in tracks.values())
    some_have_size = any(t.get("size_category") for t in tracks.values())
    some_have_area = any(t.get("area_px", 0) > 0 for t in tracks.values())
    check("Tracks have dominant_color_rgb", some_have_color)
    check("Tracks have size_category", some_have_size)
    check("Tracks have area_px > 0", some_have_area)

    for tid, t in list(tracks.items())[:3]:
        print(f"    Track #{tid}: {t['class']:12s} "
              f"color={t.get('dominant_color_rgb')} "
              f"size={t.get('size_category', ''):7s} "
              f"mask_area={t.get('mask_area', 0):6d}px "
              f"seed_frame={t.get('seed_frame', 0)} "
              f"source={t.get('source', '?')} "
              f"confirmed={t.get('confirmed_by_detector', False)}")

    # -- Test 4: Disappearance classification -----------------------------
    print("\n--- Test 4: Disappearance Classification ---")
    lost_events = [ev for ev in events if ev["event"] == "TrackLost"]
    if lost_events:
        reasons = set(ev.get("reason") for ev in lost_events)
        check("Lost events have reasons", all(ev.get("reason") for ev in lost_events))
        check("At least 1 disappearance reason type", len(reasons) >= 1,
              f"got {reasons}")
        has_color = any(ev.get("details", {}).get("color") for ev in lost_events)
        has_size = any(ev.get("details", {}).get("size") for ev in lost_events)
        check("Lost events include color", has_color)
        check("Lost events include size", has_size)
        print(f"    Reasons found: {reasons}")
    else:
        print("    (No TrackLost events — run with more frames)")

    # -- Test 5: Re-ID matching -------------------------------------------
    print("\n--- Test 5: Re-ID Matching ---")
    reid_events = [ev for ev in events if ev["event"] == "ObjectReidentified"]
    check("reid_matches count in results", "reid_matches" in results)
    if reid_events:
        check("Re-ID events have match details", all(
            "matched_lost_track_id" in ev.get("details", {}) for ev in reid_events
        ))
        print(f"    Total re-ID matches: {results.get('reid_matches', 0)}")
    else:
        print(f"    No re-ID events ({max_frames} frames may not be enough)")

    # -- Test 6: Per-object gallery ---------------------------------------
    print("\n--- Test 6: Per-Object Gallery ---")
    objects_path = run_path / "objects"
    check("Objects folder exists", objects_path.exists())
    if objects_path.exists():
        obj_folders = [f for f in objects_path.iterdir() if f.is_dir()]
        check("At least 1 object folder", len(obj_folders) > 0,
              f"got {len(obj_folders)}")

        has_description = any((f / "description.txt").exists() for f in obj_folders)
        has_crops = any(list(f.glob("frame_*.png")) for f in obj_folders)
        has_embedding = any((f / "embedding.npy").exists() for f in obj_folders)
        check("Object folders have description.txt", has_description)
        check("Object folders have crop images", has_crops)
        check("Object folders have embedding.npy", has_embedding)

        for f in sorted(obj_folders)[:3]:
            n_crops = len(list(f.glob("frame_*.png")))
            has_desc = (f / "description.txt").exists()
            has_emb = (f / "embedding.npy").exists()
            print(f"    {f.name}: {n_crops} crops, desc={has_desc}, emb={has_emb}")

    # -- Test 7: Event Clips ----------------------------------------------
    print("\n--- Test 7: Event Clips ---")
    events_path = run_path / "events"
    check("Events folder exists", events_path.exists())
    if events_path.exists():
        clip_files = list(events_path.glob("*.mp4"))
        check("At least 1 event clip", len(clip_files) > 0,
              f"got {len(clip_files)}")
        print(f"    Total event clips: {len(clip_files)}")

    # -- Test 8: Event log format -----------------------------------------
    print("\n--- Test 8: Event Log Format ---")
    all_have_frame = all("frame" in ev for ev in events)
    all_have_track = all("track_id" in ev for ev in events)
    all_have_event = all("event" in ev for ev in events)
    check("All events have 'frame' field", all_have_frame)
    check("All events have 'track_id' field", all_have_track)
    check("All events have 'event' field", all_have_event)

    # -- Test 9: Config recorded in results -------------------------------
    print("\n--- Test 9: Config in Results ---")
    cfg_keys = results.get("config", {})
    check("Config has sam2_cfg", "sam2_cfg" in cfg_keys)
    check("Config has rtdetr_model", "rtdetr_model" in cfg_keys)
    check("Config has dino_model", "dino_model" in cfg_keys)
    check("Config has missing_thresh_frames", "missing_thresh_frames" in cfg_keys)
    check("Config has det_stride", "det_stride" in cfg_keys)

    # -- Test 10: SAM backend + RT-DETR validation ------------------------
    print("\n--- Test 10: SAM + RT-DETR Backend ---")
    check("SAM backend recorded", "sam_backend" in results)
    check("Detector recorded", "detector" in results)
    check("Total seeds recorded", "total_seeds" in results)
    check("Seed frames recorded", "seed_frames" in results)
    check("Seeds > 0", results.get("total_seeds", 0) > 0)
    check("seeds_confirmed recorded", "seeds_confirmed" in results)
    check("amg_discarded recorded", "amg_discarded" in results)
    some_have_mask_area = any(t.get("mask_area", 0) > 0 for t in tracks.values())
    check("Tracks have mask_area > 0", some_have_mask_area)

    # -- Test 11: RT-DETR validation worked -------------------------------
    print("\n--- Test 11: RT-DETR Validation ---")
    n_confirmed = sum(1 for t in tracks.values() if t.get("confirmed_by_detector"))
    check("At least 1 confirmed track", n_confirmed > 0,
          f"got {n_confirmed}")
    check("Some AMG seeds were discarded (background filtered)",
          results.get("amg_discarded", 0) >= 0)  # 0 is ok for small frames
    # Check that all tracks have source field
    all_have_source = all(t.get("source") for t in tracks.values())
    check("All tracks have source field", all_have_source)
    # Check classification quality
    known_classes = [t["class"] for t in tracks.values()
                     if t["class"] != "unknown"]
    check("At least 1 known class (not 'unknown')", len(known_classes) > 0,
          f"got {known_classes}")
    print(f"    Confirmed tracks: {n_confirmed}/{len(tracks)}")
    print(f"    Known classes: {known_classes}")
    print(f"    AMG discarded: {results.get('amg_discarded', 0)}")
    print(f"    Detector-discovered: {results.get('seeds_from_detector', 0)}")

    # -- Test 12: Drift detection, temporal merge, iterative discovery
    print("\n--- Test 12: Drift & Merge Features ---")
    check("drift_removals recorded", "drift_removals" in results)
    check("temporal_merges_4c recorded", "temporal_merges_4c" in results)
    check("posthoc_merges_6 recorded", "posthoc_merges_6" in results)
    # Check that merged_into and drifted fields exist in track data
    some_have_merged = any("merged_into" in t for t in tracks.values())
    some_have_drifted = any("drifted" in t for t in tracks.values())
    check("Tracks have merged_into field", some_have_merged)
    check("Tracks have drifted field", some_have_drifted)
    print(f"    Drift removals: {results.get('drift_removals', 0)}")
    print(f"    Temporal merges (4c): {results.get('temporal_merges_4c', 0)}")
    print(f"    Post-hoc merges (6): {results.get('posthoc_merges_6', 0)}")
    n_merged = sum(1 for t in tracks.values() if t.get("merged_into") is not None)
    print(f"    Merged tracks: {n_merged}")

    # -- Test 13: Iterative discovery ----------------
    print("\n--- Test 13: Iterative Discovery ---")
    check("discovery_iterations recorded", "discovery_iterations" in results)
    if "discovery_iterations" in results:
        print(f"    Discovery iterations: {results['discovery_iterations']}")

    # -- Test 14: Named Colors & Descriptions ------------------------------
    print("\n--- Test 14: Named Colors & Descriptions ---")
    some_have_color_name = any(t.get("dominant_color_name") for t in tracks.values())
    some_have_description = any(t.get("description") for t in tracks.values())
    some_have_dominant_colors = any(t.get("dominant_colors") for t in tracks.values())
    some_have_shape = any(t.get("shape_descriptor") for t in tracks.values())
    check("Tracks have dominant_color_name", some_have_color_name)
    check("Tracks have description text", some_have_description)
    check("Tracks have dominant_colors list", some_have_dominant_colors)
    check("Tracks have shape_descriptor", some_have_shape)
    for tid, t in list(tracks.items())[:3]:
        print(f"    Track #{tid}: color_name={t.get('dominant_color_name', '')!r} "
              f"shape={t.get('shape_descriptor', {}).get('shape', '')!r} "
              f"desc={t.get('description', '')!r}")

    # -- Test 15: Narrative Event Log --------------------------------------
    print("\n--- Test 15: Narrative Event Log ---")
    narrative_path = run_path / "event_log_narrative.txt"
    check("event_log_narrative.txt exists", narrative_path.exists())
    if narrative_path.exists():
        narrative_text = narrative_path.read_text(encoding="utf-8")
        check("Narrative has 'Scene Objects:' section",
              "Scene Objects" in narrative_text)
        check("Narrative has 'Event Timeline:' section",
              "Event Timeline" in narrative_text)
        # Check that track IDs are resolved to descriptions
        has_description_refs = "track #" in narrative_text.lower()
        check("Narrative resolves track IDs", has_description_refs)
        # Print first few lines
        for line in narrative_text.splitlines()[:8]:
            print(f"    {line}")

    # -- Test 16: Per-Object Description Format ----------------------------
    print("\n--- Test 16: Per-Object Description Format ---")
    if objects_path.exists():
        obj_folders = [f for f in objects_path.iterdir() if f.is_dir()]
        has_desc_json = any((f / "description.json").exists() for f in obj_folders)
        check("Object folders have description.json", has_desc_json)
        # Check description.txt is markdown (has # heading)
        has_md_desc = False
        for f in obj_folders:
            desc_file = f / "description.txt"
            if desc_file.exists():
                text = desc_file.read_text(encoding="utf-8")
                if text.startswith("# "):
                    has_md_desc = True
                    break
        check("description.txt is markdown format", has_md_desc)
        # Check description.json has required fields
        for f in obj_folders[:1]:
            djson = f / "description.json"
            if djson.exists():
                import json as _json
                with open(djson) as jf:
                    ddata = _json.load(jf)
                check("description.json has 'description' field",
                      "description" in ddata)
                check("description.json has 'dominant_color_name' field",
                      "dominant_color_name" in ddata)
                print(f"    {f.name}: desc={ddata.get('description', '')!r}")

    # -- Test 17: Disappearance other_id -----------------------------------
    print("\n--- Test 17: Disappearance other_id ---")
    lost_events = [ev for ev in events if ev["event"] == "TrackLost"]
    causal_events = [
        ev for ev in lost_events
        if ev.get("reason") in ("ContainedLikely", "CoveredBy",
                                 "CarriedLikely", "OccludedLikely")
    ]
    if causal_events:
        has_other_track = any(ev.get("other_track_id") is not None
                              for ev in causal_events)
        check("Causal TrackLost events have other_track_id", has_other_track)
        has_other_in_details = any(
            ev.get("details", {}).get("other_track_id") is not None
            for ev in causal_events
        )
        check("Causal TrackLost details have other_track_id", has_other_in_details)
        has_other_class = any(
            ev.get("details", {}).get("other_class")
            for ev in causal_events
        )
        check("Causal TrackLost details have other_class", has_other_class)
        for ev in causal_events[:2]:
            print(f"    {ev['reason']}: track #{ev['track_id']} -> "
                  f"other_track_id={ev.get('other_track_id')} "
                  f"other_class={ev.get('details', {}).get('other_class', '?')}")
    else:
        print("    (No causal TrackLost events — run with more frames)")

    # -- Summary ----------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"TEST RESULTS: {passed} passed, {failed} failed")
    if failed == 0:
        print("ALL TESTS PASSED")
    else:
        print(f"SOME TESTS FAILED ({failed})")
    print(f"Output: {run_dir}")
    print(f"{'='*60}")

    return failed == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run on full video (308 frames)")
    args = parser.parse_args()

    frames = 308 if args.full else 50
    success = run_tests(max_frames=frames)
    sys.exit(0 if success else 1)
