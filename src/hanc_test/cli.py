import argparse
import sys

import httpx

from hanc_test.client import chat
from hanc_test.config import PROVIDERS, get_provider


def build_parser() ->argparse.ArgumentParser:

    parser = argparse.ArgumentParser(description="多模型命令行客户端")
    parser.add_argument("--provider", default="kimi")
    parser.add_argument("--list-providers", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--prompt", default="你好")
    # parser.add_argument("--fail-first-n", type=int, default=0)
    return parser

def main(argv=None) ->int:
    args=build_parser().parse_args(argv)
    if args.list_providers:
        for provider in PROVIDERS:
            print(provider)
        return 0

    try :
        provider = get_provider(args.provider)
        answer,attempts = chat(provider,args.prompt,backoff=1,jitter=0.2)
    except ValueError as exc:
        print(f"{exc}",file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2
    except (httpx.HTTPStatusError, httpx.RequestError) as exc:
        print(f"请求失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        import json
        print(json.dumps({"provider": args.provider, "reply": answer,"attempts": attempts},
                         ensure_ascii=False))
    else:
        print(answer)
    return 0

if __name__ == "__main__":
    sys.exit(main())