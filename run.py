import os
import uvicorn
from app.config import settings

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    print(f"🚀 Starting Convertot vLLM Gateway on http://{host}:{port}")
    print(f"🔗 Target vLLM Backend: {settings.vllm_base_url}")
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
        timeout_keep_alive=120,
        limit_concurrency=1000,
    )

