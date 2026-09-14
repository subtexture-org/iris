# Layer on top of prebuilt vlm-v1.2 with updated entrypoint.sh
FROM docker.io/goodlux/salad-forge:vlm-v1.2

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
