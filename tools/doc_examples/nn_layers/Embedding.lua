-- Example: paddle.nn.Embedding
local paddle = require "paddle"
local nn = paddle.nn

local emb = nn.Embedding{ num_embeddings = 10, embedding_dim = 4 }
-- input is an id tensor (1-based ids, C4)
local ids = paddle.full{ {2}, 1, "int64" }
local y = emb(ids)
print(y:shape())                         -- paddle.Size({2, 4})
