-- Example: paddle.nn.Embedding
local paddle = require "paddle"
local nn = paddle.nn

local emb = nn.Embedding{ num_embeddings = 10, embedding_dim = 4 }
-- 输入是 id 张量(1-based id,C4)
local ids = paddle.full{ {2}, 1, "int64" }
local y = emb(ids)
print(y:shape())                         -- {2, 4}
