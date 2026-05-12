from enum import Enum
from typing import Annotated, List
from pydantic import BaseModel, Field

class AstralPhenomenaEnum(str, Enum):
    WIND_ELEMENT= "WIND_ELEMENT"  # 风象
    WATER_SIGN= "WATER_SIGN" # 水象
    FIRE_ELEPHANT= "FIRE_ELEPHANT" # 火象
    EARTH_SIGN= "EARTH_SIGN" # 土象

class ActionEnum(str, Enum):
    GUIDE = "引导回复"
    WORDING = "话术回复"
    NONE = "None"

class MoodEnum(str, Enum):
    HAPPY = "HAPPY" # 开心
    COMFORTABLE = "COMFORTABLE" # 舒心
    CALM = "CALM" # 平静
    ANNOYING = "ANNOYING" # 烦心
    SAD = "SAD" # 难过
    ANXIETY = "ANXIETY" # 焦虑

class KnowledgeType(str, Enum):
    COMMON = "COMMON" # 通用知识
    WORDING = "WORDING" # 情绪舒缓话术

class Knowledge(BaseModel):
    docId: str
    score: float
    index: str | None = Field(default=None)
    knowledgeType: KnowledgeType | None = Field(default=None)
    knowledge: str | None = Field(default=None)

class ChatRole(str, Enum):
    USER = "USER"
    AI = "AI"

class ChatMessage(BaseModel):
    owner: ChatRole
    text: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage] # 聊天上下文
    astral: AstralPhenomenaEnum # 星象枚举
    knowledge: Knowledge | None = Field(default=None) # 知识库
    userPersona: str | None = Field(default=None) # 用户画像
    horoscopeTips: str | None = Field(default=None) # 星座运势
    systemPrompt: str | None = Field(default=None) # 外部传入系统提示词（优先级最高）

    def __repr__(self):
        return f"ChatRequest(astral={self.astral}, knowledge={self.knowledge}, messages={self.messages[-1].text}, userPersona={self.userPersona}), horoscopeTips={self.horoscopeTips}),"

    def __str__(self):
        return self.__repr__()
