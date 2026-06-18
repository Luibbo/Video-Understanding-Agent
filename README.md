```
video-understanding-agent/
│
├── checkpoints/
│   └── sam2.1_hiera_large.pt        # downloaded SAM 2 checkpoint
│
├── data/
│   ├── videos/                      # input video files for testing
│   └── frames/                      # extracted frames (auto-generated)
│
├── src/
│   ├── __init__.py
│   │
│   ├── segmentation/
│   │   ├── __init__.py
│   │   ├── predictor.py             # SAM 2 wrapper — image + video predictor
│   │   └── utils.py                 # mask → bbox crop, overlay helpers
│   │
│   ├── vlm/
│   │   ├── __init__.py
│   │   ├── client.py                # unified VLM interface (HuggingFace or Ollama)
│   │   └── prompts.py               # prompt templates for different query types
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── video_agent.py           # main orchestrator — connects SAM 2 + VLM
│   │   ├── webcam_stream.py         # threaded capture loop with frame queue
│   │   └── frame_extractor.py      # video file → frames folder (FFmpeg/OpenCV)
│   │
│   └── ui/
│       ├── __init__.py
│       └── app.py                   # Gradio Blocks layout and event wiring
│
├── outputs/
│   ├── tracked_videos/              # exported videos with mask overlays
│   └── qa_logs/                     # JSON logs of questions + answers + timestamps
│
├── notebooks/
│   ├── 01_sam2_image.ipynb          # Step 2 — test SAM 2 on single image
│   ├── 02_sam2_video.ipynb          # Step 3 — test tracking through video file
│   ├── 03_vlm_standalone.ipynb      # Step 4 — test VLM image querying
│   └── 04_integration.ipynb        # Step 5 — connect both models together
│
├── configs/
│   └── config.yaml                  # model paths, device, frame skip rate, VLM settings
│
├── tests/
│   ├── test_predictor.py
│   ├── test_vlm_client.py
│   └── test_pipeline.py
│
├── .env                             # API keys if using cloud VLM fallback
├── .gitignore                       # exclude checkpoints/, data/, outputs/
├── requirements.txt
└── README.md
```