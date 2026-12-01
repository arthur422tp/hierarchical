# 基於階層式聚類的文本檢索樹於增強式生成系統之應用：以台灣法規為例

[English](README.md) | **繁體中文**

本專案為國立政治大學 2025 年碩士論文與同名 arXiv 預印本的研究程式碼，探討如何將凝聚式階層聚類（Agglomerative Hierarchical Clustering, AHC）應用於檢索增強生成（Retrieval-Augmented Generation, RAG），並以臺灣法律文本作為實驗場域。

[![arXiv](https://img.shields.io/badge/arXiv-2506.13607-b31b1b.svg)](https://arxiv.org/abs/2506.13607)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## 論文

**Tree-Based Text Retrieval via Hierarchical Clustering in RAG Frameworks: Application on Taiwanese Regulations**

- arXiv 預印本（Chia-Heng Yu、Yen-Lung Tsai）：[arXiv:2506.13607](https://arxiv.org/abs/2506.13607) · [PDF 全文](https://arxiv.org/pdf/2506.13607) · [HTML 全文](https://arxiv.org/html/2506.13607v1)
- 碩士論文（Chia-Heng Yu，2025）：[國立政治大學學位論文典藏](https://thesis.lib.nccu.edu.tw/thesis/detail/fab3ec3f01eb7bfa55ca585d063646db/)
- DOI：[10.48550/arXiv.2506.13607](https://doi.org/10.48550/arXiv.2506.13607)

## 研究動機

傳統密集向量檢索（Dense Retrieval）通常根據查詢與文本的相似度，選取固定數量的 top-k 文本片段。然而，不同問題所需的證據範圍並不相同：固定的 k 值可能遺漏相關資訊，也可能引入過多不相關的上下文。

本研究利用階層式聚類建立文本檢索樹，根據查詢的語意選擇適當的樹節點，並以其子樹下的葉節點作為候選文本，探索自適應的檢索粒度。

## 核心方法

1. **文本向量化（Embedding）**：使用預訓練多語言向量模型將文本片段轉換為語意向量。
2. **階層式聚類（AHC）**：以餘弦距離與 Single Linkage 建立二元聚類樹。內部節點以子節點向量按其樣本數加權後正規化。
3. **樹節點檢索（Tree Search）**：以廣度優先搜尋（BFS）遍歷樹節點，比較其向量與查詢向量的餘弦距離，找出最相近的節點。
4. **子樹文本蒐集（Subtree Retrieval）**：取得選定節點下的所有葉節點文本；若候選數量超過門檻，則以餘弦相似度進一步篩選。
5. **查詢提取（Query Extraction, QE）**：可選擇先以 LLM 提取查詢中的法律事實及爭點，再進行樹檢索，最後透過領域導向的 Prompt 生成回答。

```mermaid
flowchart LR
    A[語料文本] --> B[語意向量]
    B --> C[Single Linkage 聚類樹]
    Q[使用者查詢] --> E[可選：查詢提取]
    E --> F[查詢向量]
    C --> G[BFS 最相近節點搜尋]
    F --> G
    G --> H[子樹葉節點文本]
    H --> I[條件式候選篩選]
    I --> J[LLM 生成回答]
```

本方法的初始候選範圍由子樹結構決定，而非固定的 top-k；但當候選數量超過門檻時，仍會使用 top-k 進行篩選。現有實作須遍歷樹節點，因此不保證次線性時間複雜度。內部節點的遞迴正規化亦不必然等同於所有原始葉節點向量的算術平均，詳細差異見[研究說明](docs/research.md)。

## 實驗設計與結果

論文比較三種檢索方式：

| 方法 | 說明 |
| --- | --- |
| Origin | 傳統向量內積檢索（Dense Retrieval Baseline） |
| Tree | 基於階層式聚類的文本檢索樹 |
| Tree+QE | 結合查詢提取的文本檢索樹 |

實驗採用臺灣法律文本，語料文本切分大小為 200、重疊大小為 40，Embedding 模型為 multilingual-e5-large，生成模型為 GPT-4o-mini。評估方式包含人工專家評分，以及偏重召回率的 F-beta 分數（beta = 4）。

以下為論文 Table 2 所報告的相對於 Origin 之比較結果（單尾檢定）：

| 比較項目 | 平均分數差異 | p-value | Cohen's d |
| --- | ---: | ---: | ---: |
| Tree — 綜合分數 | +0.416 | 0.027 | 0.458 |
| Tree+QE — 綜合分數 | +0.432 | 0.022 | 0.484 |
| Tree — 人工專家評分 | +0.700 | 0.050 | 0.387 |
| Tree+QE — 人工專家評分 | +0.700 | 0.013 | 0.538 |

結果顯示，在論文的特定實驗條件下，階層式檢索及結合查詢提取的方法均呈現正向的平均分數差異。這些數值是論文已報告的研究成果，而非本次程式碼整理後重新執行所得；不應直接推廣至所有語料或 RAG 應用。

完整實驗設計、統計分析與研究限制請參閱[論文全文](https://arxiv.org/html/2506.13607v1)。

## 專案結構

```text
src/
  config.py                      研究參數與可選 Reranker 設定
  retrieval/
    RAGTree_function.py          聚類樹建構、檢索與可選重排序
    generated_function.py        查詢提取及生成 Prompt
  utils/
    query_retrieval.py           FAISS 密集檢索基準方法
    word_embedding.py            文本向量化
    word_chunking.py             文本切分
  data_processing/
    data_dealer.py               語料前處理
data/                            原始文本及預先處理的 Embeddings
examples/retrieve.py             最小檢索範例
docs/research.md                 研究來源、實作差異與限制
tests/                           小型確定性測試
```

## 安裝與使用

建議使用 Python 3.10 或 3.11，並建立獨立的虛擬環境。

```bash
git clone https://github.com/arthur422tp/hierarchical.git
cd hierarchical
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.retrieve
```

Windows PowerShell 的環境啟用指令為：

```powershell
.\.venv\Scripts\Activate.ps1
```

首次執行範例時會下載 Embedding 模型。單純檢索不需要 OpenAI API Key；使用查詢提取及 LLM 生成時，則須自行提供相容的 LangChain LLM Client。

### 最小程式範例

```python
import numpy as np
from src.utils.word_embedding import WordEmbedding
from src.retrieval.RAGTree_function import create_ahc_tree, tree_search

texts = [
    "土地所有權移轉登記。",
    "都市計畫與土地使用分區管制。",
    "民事契約與代理權。",
]

model = WordEmbedding().load_model()
vectors = np.asarray(model.encode(texts))
root = create_ahc_tree(vectors, texts)

results = tree_search(
    root,
    query="土地所有權如何移轉？",
    model=model,
    chunk_size=100,
    chunk_overlap=40,
)

for passage in results:
    print(passage)
```

此處的切分參數用於查詢處理，與論文中語料文本的切分設定不同。

## 可選重排序（Optional Reranker）

2025 年 8 月新增的 Reranker 為論文發表後的延伸功能，**預設關閉**，不屬於原始論文的實驗組別。

當候選文本數量超過 `MAX_RESULTS` 時，可以啟用 Cross-Encoder Reranker，直接對查詢與候選文本配對評分：

```bash
RERANKER_ENABLE_IN_PIPELINE=true RERANKER_USE_CROSS_ENCODER=true python -m examples.retrieve
```

| 環境變數 | 用途 |
| --- | --- |
| `RERANKER_ENABLE_IN_PIPELINE` | 啟用延伸的候選重排序流程 |
| `RERANKER_USE_CROSS_ENCODER` | 選擇 Cross-Encoder；關閉時使用向量餘弦相似度 |
| `RERANKER_MODEL_NAME` | 指定 Cross-Encoder 模型，應考量語料語言 |

詳細設定見 [src/config.py](src/config.py)。上述小型範例的候選數量不足以觸發重排序，指令僅示範如何啟用設定；實際使用需提供足夠大的候選集合。

## 資料與研究重現

目前保留兩組研究語料：

- 民法總則
- 土地法與都市計畫法

每組資料包含原始文本、處理後文本與對應的 Embeddings。詳細資料格式及使用限制見[資料說明](data/README.md)。

本版本以 [2025 年 5 月 21 日的研究程式碼](https://github.com/arthur422tp/hierarchical/commit/59b45e3594ec08c456874822c849ace73c2b7f01) 為基礎，保留 [2025 年 8 月 13 日版本](https://github.com/arthur422tp/hierarchical/commit/3b229b81f35c5341298298033f7bf1367b8ad959) 的 BFS 實作及可選 Reranker。後續多層索引、Web Demo 與 PyPI 套件化內容不再納入目前的研究版本，仍可在 [Git 歷史版本](https://github.com/arthur422tp/hierarchical/tree/a62787236b763ed2e9fe181f8064b4c802b34b19) 查閱。

本專案提供研究核心程式碼，但尚不構成完整驗證的實驗重現套件：目前未包含已確認的完整專家評分資料、原始環境鎖定檔及端到端實驗執行流程。

測試指令：

```bash
python -m pytest tests -v
```

這些測試用於檢查基本檢索行為，不能替代論文實驗的完整重現。詳見[研究說明與限制](docs/research.md)。

## 引用方式

若本研究對你的工作有所幫助，請引用以下 arXiv 預印本：

```bibtex
@article{yu2025treebased,
  title={Tree-Based Text Retrieval via Hierarchical Clustering in RAG Frameworks: Application on Taiwanese Regulations},
  author={Yu, Chia-Heng and Tsai, Yen-Lung},
  journal={arXiv preprint arXiv:2506.13607},
  year={2025},
  doi={10.48550/arXiv.2506.13607}
}
```

若引用碩士論文本身，請依據[政大學位論文典藏紀錄](https://thesis.lib.nccu.edu.tw/thesis/detail/fab3ec3f01eb7bfa55ca585d063646db/) 著錄。另可使用 [CITATION.cff](CITATION.cff) 取得引用資訊。

## 授權

程式碼採用 [MIT License](LICENSE)。論文及語料可能適用不同的授權條款。本研究不構成法律意見。
