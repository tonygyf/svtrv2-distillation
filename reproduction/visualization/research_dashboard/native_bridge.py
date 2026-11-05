"""External adapter embeds research views in the unchanged SwanLab UI on 5094."""
from contextlib import asynccontextmanager
from pathlib import Path
import asyncio,httpx
from fastapi import FastAPI,Request
from fastapi.responses import FileResponse,Response
HERE=Path(__file__).parent
@asynccontextmanager
async def lifespan(app):
    app.state.client=httpx.AsyncClient(timeout=60,limits=httpx.Limits(max_connections=80,max_keepalive_connections=20),trust_env=False)
    yield
    await app.state.client.aclose()
app=FastAPI(lifespan=lifespan)
@app.get('/__ocr_bridge.js')
def script():return FileResponse(HERE/'static/native_bridge.js',media_type='application/javascript',headers={'Cache-Control':'no-store'})
@app.api_route('/{path:path}',methods=['GET','POST','PUT','PATCH','DELETE','OPTIONS','HEAD'])
async def proxy(path:str,request:Request):
    research=path=='research' or path.startswith('research/')
    target=('http://100.88.81.10:5097/'+path.removeprefix('research').lstrip('/')) if research else ('http://127.0.0.1:5098/'+path)
    if request.url.query:target+='?'+request.url.query
    headers={k:v for k,v in request.headers.items() if k.lower() not in {'host','content-length','accept-encoding','if-none-match','if-modified-since','connection'}};headers['accept-encoding']='identity'
    data=await request.body()
    for attempt in range(3):
        try:
            upstream=await request.app.state.client.request(request.method,target,headers=headers,content=data)
            break
        except httpx.RequestError:
            if attempt==2 or request.method not in {'GET','HEAD'}:return Response('结果服务正在启动，请稍后刷新。',status_code=503)
            await asyncio.sleep(.5)
    body=upstream.content;content_type=upstream.headers.get('content-type','')
    response_headers={k:v for k,v in upstream.headers.items() if k.lower() not in {'content-length','content-encoding','transfer-encoding','connection','etag','last-modified'}}
    if 'text/html' in content_type:
        text=body.decode('utf-8')
        if research:
            text=text.replace('"/static/','"/research/static/').replace("'/api/","'/research/api/").replace('"/api/','"/research/api/')
            if 'embed=1' in request.url.query:text=text.replace('</head>','<style>body>header{display:none}main{padding:16px}nav{margin-bottom:12px}</style></head>')
        else:text=text.replace('</body>','<script src="/__ocr_bridge.js"></script></body>')
        body=text.encode();response_headers['cache-control']='no-store'
    return Response(body,status_code=upstream.status_code,headers=response_headers)
