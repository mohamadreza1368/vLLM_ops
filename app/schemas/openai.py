from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: Optional[str] = None
    arguments: Optional[str] = None


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: Optional[int] = None
    id: Optional[str] = None
    type: Optional[str] = "function"
    function: Optional[Union[ToolCallFunction, Dict[str, Any]]] = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Optional[Union[str, List[Union[Dict[str, Any], str]]]] = None
    name: Optional[str] = None
    tool_calls: Optional[List[Union[ToolCall, Dict[str, Any]]]] = None
    tool_call_id: Optional[str] = None
    reasoning_content: Optional[str] = None
    reasoning: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: List[Union[ChatMessage, Dict[str, Any]]]
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = Field(default=None, alias="max_tokens")
    max_completion_tokens: Optional[int] = Field(default=None, alias="max_completion_tokens")
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    response_format: Optional[Dict[str, Any]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    stream_options: Optional[Dict[str, Any]] = None


class UsageInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: Optional[Dict[str, Any]] = None
    completion_tokens_details: Optional[Dict[str, Any]] = None


class ChatCompletionChoiceMessage(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[List[Union[ToolCall, Dict[str, Any]]]] = None
    reasoning_content: Optional[str] = None
    reasoning: Optional[str] = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionChoiceMessage
    finish_reason: Optional[str] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Optional[UsageInfo] = None


class ChatCompletionChunkDelta(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[List[Union[ToolCall, Dict[str, Any]]]] = None
    reasoning_content: Optional[str] = None
    reasoning: Optional[str] = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChatCompletionChunkChoice]
    usage: Optional[UsageInfo] = None


class ModelObject(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "vllm"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelObject]


class ModelRenameRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    target_model: Optional[str] = None
    original_model: Optional[str] = None
    alias: Optional[str] = None
    new_name: Optional[str] = None


class ModelRenameResponse(BaseModel):
    status: str = "success"
    alias: str
    target_model: str
    message: str


class ModelAliasItem(BaseModel):
    id: Optional[int] = None
    alias_name: str
    target_model: str
    created_at: str
    updated_at: str


class ModelAliasListResponse(BaseModel):
    status: str = "success"
    aliases: List[ModelAliasItem]
