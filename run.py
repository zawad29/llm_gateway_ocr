import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8100")),
        reload=False,
    )
