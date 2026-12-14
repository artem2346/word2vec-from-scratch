# Deriving the gradients by hand

This document shows where every formula in `backward()` comes from. It follows my handwritten notes ([page 1](derivation_page1.png), [page 2](derivation_page2.png)), cleaned up and explained step by step.

The idea throughout is simple: **instead of guessing matrix formulas, write out a tiny example element by element, take ordinary derivatives, and only then notice which matrix multiplication produces the same numbers.**

---

## 0. The setup

To keep things small, take one training pair, a vocabulary of **3 words** and embeddings of size **2**.

```text
x  ──·W1──►  h  ──·W2──►  z  ──softmax──►  p  ──cross-entropy──►  L
(1×3)        (1×2)        (1×3)            (1×3)                  number
```

| Symbol | Meaning | Shape |
|---|---|---|
| $x = [x_1, x_2, x_3]$ | one-hot vector of the center word | 1×3 |
| $W_1$ | embedding matrix (the thing we actually want) | 3×2 |
| $h = [h_1, h_2]$ | embedding of the center word, $h = x W_1$ | 1×2 |
| $W_2$ | output matrix | 2×3 |
| $z = [z_1, z_2, z_3]$ | logits (raw scores), $z = h W_2$ | 1×3 |
| $p = [p_1, p_2, p_3]$ | probabilities, $p = \text{softmax}(z)$ | 1×3 |
| $y = [y_1, y_2, y_3]$ | one-hot vector of the correct context word | 1×3 |
| $L$ | the loss | number |

**Goal:** find $\frac{\partial L}{\partial W_1}$ and $\frac{\partial L}{\partial W_2}$, i.e. how much the loss changes when we nudge each weight. Then gradient descent moves every weight a little in the direction that lowers the loss.

We go **backwards**, from $L$ to the weights, using the chain rule:

```text
L  ◄──  p  ◄──  z  ◄──  W2
                z  ◄──  h  ◄──  W1
```

---

## 1. Softmax + cross-entropy → `dZ = P − Y`

### Write out the forward pass

Softmax turns logits into probabilities. Let $S = e^{z_1} + e^{z_2} + e^{z_3}$, then

$$
p_1 = \frac{e^{z_1}}{S}, \qquad p_2 = \frac{e^{z_2}}{S}, \qquad p_3 = \frac{e^{z_3}}{S}
$$

Cross-entropy loss:

$$
L = -\left( y_1 \ln p_1 + y_2 \ln p_2 + y_3 \ln p_3 \right)
$$

Say the correct word is the second one, so $y = [0, 1, 0]$. Two of the three terms are multiplied by zero and disappear:

$$
L = -\ln p_2
$$

In words: **the loss only cares about the probability of the correct word.**

### The key trick: open up the logarithm

Substitute $p_2 = e^{z_2} / S$ and use two facts, $\ln\frac{a}{b} = \ln a - \ln b$ and $\ln(e^x) = x$:

$$
L = -\ln \frac{e^{z_2}}{S} = -\left( z_2 - \ln S \right) = -z_2 + \ln\left(e^{z_1} + e^{z_2} + e^{z_3}\right)
$$

This form is much easier to differentiate: the first term is just $-z_2$, and the second is a log of a sum.

We also need $\frac{d}{dx}\ln(x) = \frac{1}{x}$, so by the chain rule

$$
\frac{\partial \ln S}{\partial z_i} = \frac{1}{S} \cdot \frac{\partial S}{\partial z_i} = \frac{e^{z_i}}{S} = p_i
$$

(only the $e^{z_i}$ term of $S$ depends on $z_i$; the others act as constants).

### Differentiate with respect to each logit

**With respect to $z_1$** (treat $z_2, z_3$ as constants):

$$
\frac{\partial L}{\partial z_1} = \underbrace{0}_{\text{from } -z_2} + \underbrace{p_1}_{\text{from } \ln S} = p_1
$$

**With respect to $z_2$** (the correct word):

$$
\frac{\partial L}{\partial z_2} = \underbrace{-1}_{\text{from } -z_2} + \underbrace{p_2}_{\text{from } \ln S} = p_2 - 1
$$

**With respect to $z_3$:**

$$
\frac{\partial L}{\partial z_3} = 0 + p_3 = p_3
$$

### Put them together

$$
dz = [\,p_1,\; p_2 - 1,\; p_3\,] = [p_1, p_2, p_3] - [0, 1, 0] = p - y
$$

**This is the most important result of the whole derivation.** All the complexity of softmax and logarithms collapses into "what the model predicted minus what it should have predicted".

How to read it:
- for the correct word, $p_2 - 1$ is **negative** → gradient descent **increases** its logit;
- for wrong words, $p_i$ is **positive** → their logits are **decreased**, and the more probability the model wrongly gave a word, the harder it gets pushed down.

### For a batch

The loss is the **average** over $M$ training pairs, so each pair's gradient is divided by $M$:

$$
dZ = \frac{P - Y}{M}
$$

where $P$ and $Y$ are now matrices with one row per training pair.

---

## 2. Gradient for `W2`: `dW2 = Hᵀ · dZ`

### Write out every logit

$$
h = [h_1, h_2], \qquad
W_2 = \begin{bmatrix} w_{11} & w_{12} & w_{13} \\ w_{21} & w_{22} & w_{23} \end{bmatrix}
$$

$$
z = h W_2 \quad\Longrightarrow\quad
\begin{aligned}
z_1 &= h_1 w_{11} + h_2 w_{21} \\
z_2 &= h_1 w_{12} + h_2 w_{22} \\
z_3 &= h_1 w_{13} + h_2 w_{23}
\end{aligned}
$$

### Differentiate with respect to one weight

Weight $w_{11}$ appears **only** in $z_1$, multiplied by $h_1$. So by the chain rule:

$$
\frac{\partial L}{\partial w_{11}} = \frac{\partial L}{\partial z_1} \cdot \frac{\partial z_1}{\partial w_{11}} = dz_1 \cdot h_1
$$

The same reasoning works for every weight: $w_{ij}$ sits only in $z_j$, next to $h_i$, so

$$
\frac{\partial L}{\partial w_{ij}} = h_i \cdot dz_j
$$

### Collect into a matrix

$$
dW_2 =
\begin{bmatrix}
h_1\,dz_1 & h_1\,dz_2 & h_1\,dz_3 \\
h_2\,dz_1 & h_2\,dz_2 & h_2\,dz_3
\end{bmatrix}
$$

Each entry sits in the same position as the weight it belongs to. This matrix is exactly a **column** $h$ times a **row** $dz$:

$$
dW_2 = \begin{bmatrix} h_1 \\ h_2 \end{bmatrix} \cdot [\,dz_1,\; dz_2,\; dz_3\,] = h^T \cdot dz
\qquad (2\times1)\cdot(1\times3) = (2\times3)
$$

That is why $h$ has to be **transposed**: it is stored as a row, but here it is needed as a column.

---

## 3. Passing the gradient to the hidden layer: `dH = dZ · W2ᵀ`

To reach $W_1$, we first need $\frac{\partial L}{\partial h}$.

### One input, several paths

Look at the equations for $z$ again: $h_1$ appears in **all three** logits.

```text
       ┌──► z1 ──┐
h1 ────┼──► z2 ──┼──► L
       └──► z3 ──┘
```

When a variable affects the loss through several paths, **the contributions of all paths are added up**:

$$
\frac{\partial L}{\partial h_1}
= \frac{\partial L}{\partial z_1}\frac{\partial z_1}{\partial h_1}
+ \frac{\partial L}{\partial z_2}\frac{\partial z_2}{\partial h_1}
+ \frac{\partial L}{\partial z_3}\frac{\partial z_3}{\partial h_1}
$$

From the equations, $\frac{\partial z_1}{\partial h_1} = w_{11}$, $\frac{\partial z_2}{\partial h_1} = w_{12}$, $\frac{\partial z_3}{\partial h_1} = w_{13}$, so

$$
dh_1 = dz_1\, w_{11} + dz_2\, w_{12} + dz_3\, w_{13}
$$

$$
dh_2 = dz_1\, w_{21} + dz_2\, w_{22} + dz_3\, w_{23}
$$

### Collect into a matrix

Both lines are "row $dz$ times something". Each $dh_i$ uses **row $i$** of $W_2$, which means we need the rows of $W_2$ to become columns:

$$
dh = [\,dz_1,\; dz_2,\; dz_3\,] \cdot
\begin{bmatrix} w_{11} & w_{21} \\ w_{12} & w_{22} \\ w_{13} & w_{23} \end{bmatrix}
= dz \cdot W_2^T
\qquad (1\times3)\cdot(3\times2) = (1\times2)
$$

---

## 4. Gradient for `W1`: `dW1 = Xᵀ · dH`

This is the same situation as step 2, one layer earlier: $h = x W_1$ has the same structure as $z = h W_2$.

$$
x = [x_1, x_2, x_3], \qquad
W_1 = \begin{bmatrix} w_{11} & w_{12} \\ w_{21} & w_{22} \\ w_{31} & w_{32} \end{bmatrix}
$$

$$
\begin{aligned}
h_1 &= x_1 w_{11} + x_2 w_{21} + x_3 w_{31} \\
h_2 &= x_1 w_{12} + x_2 w_{22} + x_3 w_{32}
\end{aligned}
$$

Weight $w_{ij}$ appears only in $h_j$, multiplied by $x_i$:

$$
\frac{\partial L}{\partial w_{ij}} = x_i \cdot dh_j
$$

$$
dW_1 =
\begin{bmatrix}
x_1\,dh_1 & x_1\,dh_2 \\
x_2\,dh_1 & x_2\,dh_2 \\
x_3\,dh_1 & x_3\,dh_2
\end{bmatrix}
= \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} \cdot [\,dh_1,\; dh_2\,]
= x^T \cdot dh
\qquad (3\times1)\cdot(1\times2) = (3\times2)
$$

### A nice consequence of one-hot input

$x$ is one-hot, e.g. $x = [0, 1, 0]$. Then the first and third rows of $dW_1$ are all zeros, and only the **second row** is non-zero. So one training pair changes **only the embedding of its own center word**. That is why $X W_1$ is really just "pick a row", and why real implementations use index lookups instead of one-hot vectors.

---

## 5. From one example to a batch

Everything above was for one training pair. With $M$ pairs stacked as rows ($X$ is $M\times3$, $H$ is $M\times2$, $dZ$ is $M\times3$), the gradient for each weight is the **sum of the gradients from all pairs**.

Matrix multiplication does that summation automatically. For example, one entry of $H^T dZ$ is

$$
(H^T dZ)_{ij} = \sum_{n=1}^{M} H_{ni}\, dZ_{nj}
$$

which is exactly "add up $h_i \cdot dz_j$ over all pairs". The $\frac{1}{M}$ is already inside $dZ$, so the formulas stay the same.

---

## 6. Gradient descent

With both gradients computed **from the same current weights**, update both matrices at once:

$$
W_1^{\text{new}} = W_1^{\text{old}} - \text{lr} \cdot dW_1
\qquad
W_2^{\text{new}} = W_2^{\text{old}} - \text{lr} \cdot dW_2
$$

The minus sign means "go against the gradient", i.e. in the direction where the loss gets smaller. Then the next step recomputes everything with the new weights.

---

## Summary

| Step | Formula | Shape (batch of 24, vocab 8, dim 3) | Where it comes from |
|---|---|---|---|
| Logits | $dZ = (P - Y)/M$ | 24×8 | softmax + cross-entropy, section 1 |
| Output weights | $dW_2 = H^T dZ$ | 3×8 | $w_{ij}$ only affects $z_j$, section 2 |
| Hidden layer | $dH = dZ\, W_2^T$ | 24×3 | $h_i$ affects every $z_j$, sum over paths, section 3 |
| Embeddings | $dW_1 = X^T dH$ | 8×3 | same as $W_2$, one layer earlier, section 4 |

## A lesson learned along the way

My first attempt (top of page 1) treated matrices like plain numbers and gave $dW_2 = h \cdot dz$ and $dh = dz \cdot W_2$, without transposes. Those shapes don't even match. Writing everything out element by element is what showed where the transposes come from.

**Rule of thumb:** for matrices, the chain rule tells you *which* quantities to multiply, but the *order* and the *transposes* have to be derived, not guessed. When in doubt, write out a 2×3 example by hand.
