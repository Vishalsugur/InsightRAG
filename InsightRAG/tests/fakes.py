"""A scripted chat model so the agent can be tested offline, without an API key."""
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class ScriptedChatModel(GenericFakeChatModel):
    """Replays a fixed list of AIMessages (which may contain tool calls)."""

    def bind_tools(self, tools, **kwargs):
        return self
