---
title: "从普通多轮 SFT 到 Agentic 多轮 SFT：上下文不再相等之后"
date: 2026-11-10T20:00:00+08:00
draft: false
tags: ["SFT", "Agent", "多轮训练", "Attention", "LLM 后训练"]
categories: ["AI 技术思考"]
math: true
summary: "从传统 Multi-turn SFT 的前缀复用出发，分析 Agent 删除 Thinking 时的 Attention 泄漏、上下文重建与 Context DAG 是否值得。"
---

<style>
.ag-note{border-left:3px solid #444;padding:8px 16px;background:#f7f7f7;margin:1em 0}
.ag-lead{font-size:1.1rem}
.ag-flow{font:14px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;background:#f8f8f8;padding:12px;white-space:pre;overflow:auto;border-radius:8px}
.ag-matrices{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:1em 0}
.ag-panel{border:1px solid #ddd;border-radius:10px;padding:16px;overflow-x:auto}
.ag-panel h3{margin:0 0 5px}
.ag-matrix{border-collapse:separate;border-spacing:3px;font-size:13px;margin:14px auto}
.ag-matrix th,.ag-matrix td{min-width:30px;height:28px;text-align:center;padding:1px 3px}
.ag-matrix td.y{background:#d7eee5;border-radius:4px;color:#145c42;font-weight:700}
.ag-matrix td.n{background:#f0f0f0;border-radius:4px;color:#999}
.ag-matrix td.w{background:#f7d9d9;color:#902828;border-radius:4px;font-weight:700}
.ag-legend{font-size:13px;color:#666}
.ag-tag{font-size:12px;border-radius:4px;padding:3px 6px;background:#f2f2f2;display:inline-block;margin:2px 0}
.ag-compare{width:100%;border-collapse:collapse;font-size:14px;margin:1em 0}
.ag-compare th,.ag-compare td{border-bottom:1px solid #e8e8e8;text-align:left;padding:10px;vertical-align:top}
@media(max-width:750px){.ag-matrices{grid-template-columns:1fr}.ag-matrix th,.ag-matrix td{min-width:27px}}
</style>

<p class="ag-lead">传统多轮 SFT 能够一次 Forward 优化所有轮次，是因为每轮上下文与完整轨迹具有天然的前缀关系。Agent 删除 Thinking、RAG 或压缩历史后，这个条件失效。我们是否还应该追求"一条轨迹一次训练"？</p>

<div class="ag-note"><b>先说结论：</b>多轮联合 SFT 相对拆轮训练的主要优势是共享前缀计算，而不是更强的监督信号。Agentic SFT 中，文本相同不代表隐藏状态可以复用。复杂的 Context DAG 在理论上可行，但应先以按实际上下文拆样本 + Packed SFT 作为可靠基线。</div>

## 1. 传统 Multi-turn SFT：为什么一条轨迹就能训练？

设完整对话为 \(H=[x_0,y_0,x_1,y_1,\ldots,x_T,y_T]\)。每轮预测为 \(P_\theta(y_t\mid C_t)\)，其中 \(C_t=[x_0,y_0,\ldots,x_t]\)。常见的两种数据组织如下：

<div class="ag-flow">逐轮拆分： [x₀] → y₀
          [x₀,y₀,x₁] → y₁
          [x₀,y₀,x₁,y₁,x₂] → y₂

联合多轮： [x₀,y₀,x₁,y₁,x₂,y₂]
           仅 Assistant 输出计算 Loss</div>

只要可见上下文、标签、权重和位置语义相同，二者优化的 token-level 条件似然目标相同：

\[\mathcal L=-\sum_t\log P_\theta(y_t\mid C_t).\]

**联合训练的收益主要是计算复用。**完整历史逐轮展开会反复处理已经出现过的 Token；联合序列只需要处理一次。若共有 \(n\) 轮，每轮长度近似为 \(L\)，拆分样本处理的 Token 数为 \(\frac{n(n+1)}2 L\)，联合训练为 \(nL\)，比值为 \((n+1)/2\)。这是 Token 数的对比，**不是实际训练速度的倍数**，长序列的 Attention 复杂度和硬件效率仍需计入。

这个复用成立的前提是：下一轮上下文恰好延长上一轮历史，即 \(C_{t+1}=[C_t,y_t,x_{t+1}]\)。

## 2. Agentic SFT 的变化：Context 不再等于完整历史

Agent 可能在轮次之间删除历史 Thinking、丢弃 Tool/RAG 结果，或用摘要替换历史。此时实际可见上下文变为 \(C_t=g(H_{<t},x_t)\)，通常不再是原始轨迹的线性前缀。

我们必须同时回答两件事：**训练目标是否使用了推理时真正可见的信息？这些目标能否仍在同一次计算中共享历史表示？**

## 3. 从最简单的例子开始：删除历史 Thinking

设原始轨迹为 \([x_0,z_0,y_0,x_1,z_1,y_1]\)，其中 \(z\) 为 Thinking。希望第一轮监督 \(z_0,y_0\)，但第二轮不保留 \(z_0\)：

\[\mathcal L_0=-\log P_\theta(z_0,y_0\mid x_0),\quad \mathcal L_1=-\log P_\theta(z_1,y_1\mid x_0,y_0,x_1).\]

如果只给历史 Thinking 设置 **Loss Mask = 0**，它仍然可以被后续 Token 注意到；因此需要讨论 Attention 可见性。

## 4. 两张 Attention Mask：看起来正确与真正正确

下图的行表示 Query，列表示 Key。绿色 ✓ 表示允许访问，灰色 · 表示禁止访问。每个符号代表一个 Token Block，块内仍按 Causal Attention；这些是**概念性可见性矩阵，并非训练代码**。

<div class="ag-matrices">
<div class="ag-panel"><h3>A. 原始轨迹：只屏蔽 z₀</h3><p class="muted">[x₀,z₀,y₀,x₁,z₁,y₁]</p>
<table class="ag-matrix"><thead><tr><th>Q\K</th><th>x₀</th><th>z₀</th><th>y₀</th><th>x₁</th><th>z₁</th><th>y₁</th></tr></thead><tbody>
<tr><th>x₀</th><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>z₀</th><td class="y">✓</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>y₀</th><td class="y">✓</td><td class="y">✓</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>x₁</th><td class="y">✓</td><td class="n">·</td><td class="w">✓</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>z₁</th><td class="y">✓</td><td class="n">·</td><td class="w">✓</td><td class="y">✓</td><td class="y">✓</td><td class="n">·</td></tr>
<tr><th>y₁</th><td class="y">✓</td><td class="n">·</td><td class="w">✓</td><td class="y">✓</td><td class="y">✓</td><td class="y">✓</td></tr>
</tbody></table>
<p><b>问题：</b>虽然第二轮不直接看 z₀，但 y₀ 的隐藏状态曾看到 z₀。第二轮读取 y₀ 的 K/V，仍可能间接拿到被删除的信息。</p><p class="ag-tag">z₀ → h(y₀) → h(z₁)（跨层路径）</p></div>
<div class="ag-panel"><h3>B. 复制 y₀：两条上下文路径</h3><p class="muted">[x₀,z₀,y₀ᴬ,y₀ᴮ,x₁,z₁,y₁]</p>
<table class="ag-matrix"><thead><tr><th>Q\K</th><th>x₀</th><th>z₀</th><th>y₀ᴬ</th><th>y₀ᴮ</th><th>x₁</th><th>z₁</th><th>y₁</th></tr></thead><tbody>
<tr><th>x₀</th><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>z₀</th><td class="y">✓</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>y₀ᴬ</th><td class="y">✓</td><td class="y">✓</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>y₀ᴮ</th><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>x₁</th><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="y">✓</td><td class="y">✓</td><td class="n">·</td><td class="n">·</td></tr>
<tr><th>z₁</th><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="y">✓</td><td class="y">✓</td><td class="y">✓</td><td class="n">·</td></tr>
<tr><th>y₁</th><td class="y">✓</td><td class="n">·</td><td class="n">·</td><td class="y">✓</td><td class="y">✓</td><td class="y">✓</td><td class="y">✓</td></tr>
</tbody></table>
<p><b>改进：</b>y₀ᴬ 用于第一轮监督；y₀ᴮ 使用不含 z₀ 的合法上下文重新计算，仅为第二轮提供历史表示。</p><p class="ag-tag">x₀ → z₀ → y₀ᴬ（训练路径）</p><p class="ag-tag">x₀ → y₀ᴮ → x₁ → z₁ → y₁（延续路径）</p></div>
</div>

<p class="ag-legend">图中红色单元格标出 A 中造成间接泄漏的访问：后续轮次读取包含 z₀ 信息的 y₀ 表示。B 中 y₀ᴬ 与 y₀ᴮ 的文本相同，但其隐藏状态必须分别计算。</p>

### 为什么 A 存在跨层泄漏？

第一轮 \(y_0\) 可以关注 \(z_0\)，所以其高层表示 \(h_{y_0}^{(l)}\) 可能已编码 \(z_0\)。第二轮在后续 Transformer 层关注 \(y_0\) 时，就可能通过这份表示间接获取 \(z_0\)。**限制直接 Attention 边，不代表限制了所有跨层信息路径。**

### 为什么 B 可以避免？

同样的文本 \(y_0\) 需要两种上下文下的状态：

\[h_{y_0}^{A}=f_\theta(x_0,z_0,y_0),\qquad h_{y_0}^{B}=f_\theta(x_0,y_0).\]

复制 Token 不是复制已经污染的 K/V，而是**为 y₀ᴮ 重新计算所有必要层的表示**，同时令第二轮仅访问 \(x_0,y_0^B,x_1\) 等合法路径。第一轮与第二轮的目标便可以放在一个具有分支的计算图上联合计算。

此示意省略了细粒度的 next-token label 对齐、各块内部因果关系及 Position ID。实现时，y₀ᴮ 应按照"删除 z₀ 后"的位置语义计算；历史回答的文本本身携带的结论是合法信息，不属于隐藏状态泄漏。

## 5. Context DAG 真的值得吗？

在上述两轮例子中，设各块长度依次为 \(a=|x_0|,b=|z_0|,c=|y_0|,d=|x_1|,e=|z_1|+|y_1|\)。拆成两个独立 SFT 样本的 Token 总量为：

\[N_{\rm split}=2a+b+2c+d+e.\]

共享 x₀、但复制 y₀ 的分支式计算图为：

\[N_{\rm DAG}=a+b+2c+d+e.\]

**只节省了一个 \(x_0\) 的重复处理：** \(N_{\rm split}-N_{\rm DAG}=a\)。如果 Thinking 很长而公共前缀很短，节省比例可能很小。复杂的 Attention Routing、位置编码管理、特殊 Kernel 与调试成本可能反而得不偿失。

随着轮数增加，收益取决于**合法且表示完全一致的共享计算**占比，而非轮数本身。尤其经过多次 Compression 或状态重写后，重用范围可能更加有限。

## 6. Packed SFT 到底解决什么？

**Packing 不等于上下文共享。**一种实用方案是为每个决策点重建真实可见上下文，再将独立样本放入同一批次或 Token Buffer，利用 Block-diagonal Causal Attention 隔离不同样本、减少 Padding。这种 Packed SFT 可以高效组织数据，但仍会重复计算重叠前缀。

<table class="ag-compare"><thead><tr><th>训练组织</th><th>上下文正确性</th><th>计算复用</th><th>复杂度</th></tr></thead><tbody>
<tr><td>传统多轮 SFT</td><td>完整历史场景成立</td><td>线性前缀天然复用</td><td>低</td></tr>
<tr><td>逐轮重建 + Packing</td><td>容易严格验证</td><td>不自动共享历史</td><td>低～中</td></tr>
<tr><td>Context DAG + 状态分叉</td><td>正确实施时成立</td><td>共享合法公共节点</td><td>高</td></tr>
</tbody></table>

## 7. 从 Thinking 删除推广到 RAG 与 Compression

RAG/Tool 返回被删除时，历史回答的隐藏状态同样可能编码旧结果；但外部 Tool Result 通常是输入观察，而不是模型自己生成的监督目标。Context Compression 更进一步，可能以摘要 \(m_t=\operatorname{Compress}(H_t)\) 取代完整历史，并要求后续使用 \([m_t,x_{t+1}]\)。因此除了隔离注意力，还需要验证目标答案是否仍能由压缩后的上下文合理支持。

## 8. 工程结论

<div class="ag-note"><b>先做正确，再谈共享：</b>以真实 Runtime 的 Context Reconstruction 生成每个决策点的 SFT 样本，以逐轮展开 + Packing 作为基线；只有当 Profiling 表明重复前缀的计算成本显著时，再研究共享前缀、状态分叉和 Context DAG。</div>

传统 Multi-turn SFT 的结构性便利是：**共享历史即共享计算**。Agentic SFT 的新边界则是：**共享文本并不一定能够共享隐藏状态**。这才是从普通多轮训练迁移到 Agentic 多轮训练时真正值得注意的变化。


