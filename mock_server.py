import json
from http.server import BaseHTTPRequestHandler, HTTPServer
#增加deepseek响应格式
# FAKE_REPLY_ds ={
#     "id":"2dbac535-d244-4c55-ba35-98fbee4b6c42",
#     "object":"chat.completion","created":1796812948,
#     "model":"deepseek-flash",
#     "choices":[{
#         "index":0,
#         "message":{
#             "role":"assistant",
#             "content":"2",
#             "reasoning_content":"We need answer simple. Need maybe just 2. "
#         },
#         "logprobs":null,
#         "finish_reason":"stop"
#     }
#     ],
#     "usage":{
#         "prompt_tokens":34,
#         "completion_tokens":14,
#         "total_tokens":48,
#         "prompt_tokens_details":{
#             "cached_tokens":0
#         },
#         "completion_tokens_details":{
#             "reasoning_tokens":12
#         },
#         "prompt_cache_hit_tokens":0,
#         "prompt_cache_miss_tokens":34},
#     "system_fingerprint":"bc19ba97cbe016479903222bb1578db6"
# }

FAKE_REPLY = {
    "id":"chatcmpl-6ad1a69122a6aa17afb667778",
    "object":"chat.completion",
    "created":180124561,
    "model":"kimi-k2.6",
    "choices":[
        {
            "index":0,
            "message":{
                "role":"assistant",
                "content":"我是mock，模拟本地假服务.",
                "reason_content":""
            },
                "finish_content":"stop"
        }
    ],
    "usage":{
        'prompt_tokens': 11,
        'completion_tokens': 283,
        'total_tokens': 294
    }
}
fail_state = {"remaining": 0}
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        """HTTP协议把一次交互定死成两半：读请求 → 写响应。响应还必须按
        "状态行 → 响应头 → 空行 → 响应体"
        的顺序发，顺序乱了客户端解析不了"""
        """ 
        http: // 127.0.0.1: 8000 / v1 / chat / completions?x = 1
        └─┬─┘ └──────┬───────┘   └─────────┬─────────┘     └─┬─┘
        scheme  host: port                path             query
        """
        # 1. 打印请求体
        length = int(self.headers.get('Content-Length',0)) #获取content_length的值，
        post_data = self.rfile.read(length).decode("utf-8")
        print(f"收到请求：{self.path}")
        print(f"请求体：{post_data}")
        # 2. 判断路径，不对就回 404
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        # 新增计数器
        n = self.headers.get("X-Fail-First-N")
        print(f"{__file__}:fail_first_n:{n}")
        if n is  not None and fail_state["remaining"] == 0:
            fail_state["remaining"] = int(n)
        if fail_state["remaining"] > 0:
            fail_state["remaining"] -= 1
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "mock fail"}}')
            return

        # 3. 返回 OpenAI 格式的假 JSON
        payload = json.dumps(FAKE_REPLY, ensure_ascii=False).encode("utf-8")#序列化，把json字段序列化为字符串，编码
        self.send_response(200)  #状态行
        self.send_header("Content-type", "application/json; charset=utf-8") #响应头
        self.send_header("content-length", str(len(payload)))   #响应头
        self.end_headers()  #空行
        self.wfile.write(bytes(payload)) #响应体

if __name__ == "__main__":

    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("假服务已启动：http://127.0.0.1:8000")
    server.serve_forever()













# import json
# from http.server import BaseHTTPRequestHandler, HTTPServer
#
# # 假的模型回复，结构照抄 OpenAI 格式
# FAKE_REPLY = {
#     "id": "chatcmpl-mock-001",
#     "object": "chat.completion",
#     "model": "kimi-k2.6",
#     "choices": [
#         {
#             "index": 0,
#             "message": {"role": "assistant", "content": "你好，我是本地假模型！"},
#             "finish_reason": "stop",
#         }
#     ],
#     "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
# }
#
#
# class Handler(BaseHTTPRequestHandler):
#     def do_POST(self):
#         # 1. 读出对方发来的请求体
#         length = int(self.headers.get("Content-Length", 0))
#         body = self.rfile.read(length)
#         print(f"收到请求：{self.path}")
#         print(f"请求体：{body.decode('utf-8')}")
#
#         # 2. 路径不对就回 404——顺便亲手复现你昨天踩的坑
#         if self.path != "/v1/chat/completions":
#             self.send_response(404)
#             self.end_headers()
#             return
#
#         # 3. 返回 OpenAI 格式的假 JSON
#         payload = json.dumps(FAKE_REPLY, ensure_ascii=False).encode("utf-8")
#         self.send_response(200)
#         self.send_header("Content-Type", "application/json; charset=utf-8")
#         self.send_header("Content-Length", str(len(payload)))
#         self.end_headers()
#         self.wfile.write(payload)
#
#
# if __name__ == "__main__":
#     server = HTTPServer(("127.0.0.1", 8000), Handler)
#     print("假服务已启动：http://127.0.0.1:8000")
#     server.serve_forever()

# curl.exe -X POST http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{}"