# salad-vlm: Qwen3.8-27B-FP8 on vLLM for RTX 5090 (Blackwell sm_120).
# Layer the entrypoint on the prebuilt vlm-v1.2 base; weights are fetched at boot
# (a 40 GB image with baked weights could not pull inside Salad's startup window).
FROM docker.io/goodlux/salad-forge:vlm-v1.2

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
