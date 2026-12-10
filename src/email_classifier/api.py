from fastapi import FastAPI, Body
from fastapi.concurrency import run_in_threadpool
from typing import Annotated

from .fasttext_test.fasttext_predict import predict as predict_v1
from .bert import predict_email as predict_v2

import time

app = FastAPI()

app.frontend("/", directory="frontend")


@app.post('/v1/email/classify')
async def classify_v1(content: Annotated[str, Body(embed=True)]):
    start_time = time.perf_counter()
    label = predict_v1(content)
    end_time = time.perf_counter()
    return {
        'content': content,
        'duration': f'{end_time - start_time:.2f}s',
        'classify': label,
    }


@app.post('/v2/email/classify')
async def classify_v2(content: Annotated[str, Body(embed=True)]):
    start_time = time.perf_counter()
    label = await run_in_threadpool(predict_v2, content)
    end_time = time.perf_counter()
    return {
        'content': content,
        'duration': f'{end_time - start_time:.2f}s',
        'classify': label,
    }
