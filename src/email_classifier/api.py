from fastapi import FastAPI, Body
from typing import Annotated

import time, asyncio

app = FastAPI()


@app.post('/v1/email/classify')
async def classify(content: Annotated[str, Body(embed=True)]):
    start_time = time.perf_counter()
    await asyncio.sleep(3)  # 阻塞 3 秒模拟预测耗时
    end_time = time.perf_counter()
    return {
        'content': content,
        'duration': f'{end_time - start_time:.2f}s',
        'classify': f'非垃圾邮件'  # 先写死占个位置
    }
