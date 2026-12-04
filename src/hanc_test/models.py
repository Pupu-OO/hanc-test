from pydantic import BaseModel,Field

class ChatMessage(BaseModel):
    role: str
    content: str

class Choices(BaseModel):
    index: int = 0
    message:ChatMessage
    finish_reason:str | None = None

class Usage(BaseModel):
    prompt_tokens:int = 0
    completion_tokens:int = 0
    total_tokens:int = 0

class ChatResponse(BaseModel):
    model:str
    choices:list[Choices] = Field(min_length=1)
    usage:Usage | None = None

    @property
    def text(self) -> str:
        return self.choices[0].message.content

class APIError(BaseModel):
    message: str = ""
    type: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    error: APIError