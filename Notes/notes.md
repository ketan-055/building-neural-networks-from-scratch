# The Spelled-Out Intro to Neural Networks and Backpropagation – Building Micrograd

**Instructor:** Andrej Karpathy

**Main objective:** Understand how neural networks learn by building a tiny automatic differentiation engine called Micrograd, and then use it to construct and train a neural network.

These notes cover the concepts, mathematics, code, examples, and implementation details discussed in the video.

---

# 1. Introduction to Micrograd

## 1.1 What is Micrograd?

- Micrograd is a small automatic gradient engine, also called an autograd engine.
- Autograd stands for automatic gradient.
- Its main purpose is to implement backpropagation.
- Backpropagation calculates how the output of a mathematical expression changes with respect to its inputs and parameters.
- This information is used to adjust neural network parameters and reduce the loss.

The central training process is:

1. Make predictions using the current parameters.
2. Calculate how wrong those predictions are using a loss function.
3. Calculate gradients using backpropagation.
4. Adjust the parameters using gradient descent.
5. Repeat the process.

Micrograd demonstrates the mathematical foundation behind automatic differentiation libraries such as PyTorch.

## 1.2 Neural networks are mathematical expressions

A neural network may look complicated, but mathematically it is a function.

It receives:
- Input data.
- Parameters such as weights and biases.

It produces predictions.

For example:

Prediction = f(Input, Weights, Biases)

A loss function then measures how well those predictions match the expected targets.

Loss = LossFunction(Prediction, Target)

A neural network is therefore a mathematical expression made up of operations such as addition, multiplication, and activation functions.

**Important idea:** Backpropagation is not limited to neural networks. It can calculate gradients through general mathematical expressions. Neural networks are one important application of that mechanism.

## 1.3 What is a forward pass?

A forward pass means evaluating a mathematical expression from its inputs to its output.

For example:

a, b → c → d → g

Each operation calculates a new value using the previous values.

The final output is obtained by evaluating all the operations in order.

## 1.4 What is a backward pass?

A backward pass starts from the final output and moves backwards through the expression.

It calculates derivatives with respect to intermediate values and original inputs.

For example, after calculating g, we can calculate:

- How much g changes when a changes.
- How much g changes when b changes.

These derivatives tell us how sensitive the output is to changes in each input.

---

# 2. Understanding Derivatives

Before implementing backpropagation, the video builds an intuition for derivatives.

## 2.1 What is a derivative?

A derivative measures how much a function's output changes when its input changes by a very small amount.

Consider:

f(x) = 3x² - 4x + 5

If we substitute x = 3:

f(3) = 3(3²) - 4(3) + 5

f(3) = 20

Now imagine increasing x slightly.

The derivative tells us:

- Whether the output will increase or decrease.
- How sensitive the output is to that small change.
- The slope of the function at that particular point.

## 2.2 Derivative definition

The mathematical definition is:

f'(x) = lim(h→0) [f(x+h) - f(x)] / h

Where:

- x is the point we are examining.
- h is a very small change in the input.
- f(x+h) - f(x) is the change in the output.
- Dividing by h gives the rate of change.

In the video, a very small value such as h = 0.001 is used to approximate the derivative numerically.

Approximate derivative = [f(x+h) - f(x)] / h

This is called a finite-difference approximation.

## 2.3 Numerical example

Suppose:

f(x) = 3x² - 4x + 5

At x = 3:

f(3) = 20

Increase x by 0.001:

f(3.001) = 20.014003

Therefore:

f'(3) ≈ (20.014003 - 20) / 0.001

f'(3) ≈ 14.003

The approximate derivative is 14.003, very close to the exact derivative of 14.

This means that around x = 3, increasing x by a tiny amount increases the output at a rate of approximately 14 times that change.

## 2.4 Interpreting the sign of a derivative

The sign tells us the direction in which the function is changing.

- Positive derivative: Increasing the input slightly increases the output.
- Negative derivative: Increasing the input slightly decreases the output.
- Zero derivative: The output is locally flat with respect to that input.

The derivative is local information. It describes what happens around the current point, not necessarily what happens after a large change.

## 2.5 Why does the video use numerical derivatives?

In a neural network, the mathematical expression can become extremely large.

Writing out the complete derivative manually would be impractical.

Instead, the video first uses numerical approximations to build intuition, then introduces automatic differentiation to calculate gradients systematically.

---

# 3. Computational Graphs

## 3.1 What is a computational graph?

A computational graph represents a mathematical expression as a graph of operations and values.

For example:

a = -4
b = 2

c = a + b

d = c × b

The graph represents:

- Input values as nodes.
- Results of operations as additional nodes.
- Connections between nodes to show which values were used to produce another value.

The graph looks conceptually like this:

a = -4       b = 2
   \         /
     c = a + b = -2
             |
        d = c × b = -4

The graph preserves the relationships between values. It does not just store the final answer.

## 3.2 Why do we need a computational graph?

Suppose we want to know how the final output changes when an original input changes.

We need to know:

- Which operations produced the output.
- Which values were involved in each operation.
- How each operation locally affects its inputs.

The computational graph stores the structure required to perform this backward calculation.

## 3.3 Value objects

Micrograd wraps ordinary numbers inside a custom Value object.

Instead of storing only:

```python
a = -4
```

We store:

```python
a = Value(-4)
```

A Value object stores more than the numerical value. It also tracks information needed for automatic differentiation.

Important attributes:

| Attribute | Purpose |
|---|---|
| data | The actual numerical value. |
| grad | The derivative accumulated for this value. |
| _prev | The previous values that produced it. |
| _op | The operation that produced this value. |
| _backward | The function used to propagate gradients backwards. |
| label | An optional label used to identify a value. |

For example, if:

```python
c = a + b
```

Then c remembers:

- Its numerical result.
- That it was produced by addition.
- That a and b were its inputs.
- How to propagate a gradient from c back to a and b.

## 3.4 Visualizing the graph

Karpathy uses Graphviz to visualize the computational graph.

- Value nodes represent actual Value objects.
- Operation nodes, such as + and *, represent the operations connecting them.
- Operation nodes are added for visualization; they are not separate Value objects in the original graph.
- Labels help identify values and follow the expression.

The visualization makes it easier to understand how a complex expression is built from smaller operations.

---

# 4. Understanding Gradients

## 4.1 What is a gradient?

A gradient tells us how the output changes with respect to a particular input.

For a function:

g = f(a, b)

We can calculate:

- ∂g/∂a
- ∂g/∂b

These are partial derivatives.

- ∂g/∂a tells us how g changes when a changes slightly, keeping b fixed.
- ∂g/∂b tells us how g changes when b changes slightly, keeping a fixed.

In Micrograd, these values are stored in:

```python
a.grad
b.grad
```

## 4.2 What does a gradient tell us?

Suppose:

∂g/∂a = 138

This means that if we increase a by a very small amount, g will increase approximately 138 times that change.

For example, if:

Change in a = 0.001

Then:

Change in g ≈ 138 × 0.001

Change in g ≈ 0.138

This is an approximation for a small change.

**Important:** The gradient is not the value of the variable. It is information about how the output responds to changes in that variable.

## 4.3 Gradient as local sensitivity

- A large absolute gradient means the output is highly sensitive to a small change in that variable.
- A small gradient means the output changes less for the same small input change.
- A zero gradient means there is no first-order change in the output from a tiny change in that variable at the current point.

---

# 5. The Chain Rule

The chain rule is the mathematical foundation of backpropagation.

## 5.1 Why do we need the chain rule?

An operation in a computational graph only knows how its own output depends on its immediate inputs.

For example:

a → d → L

The operation producing d knows the local derivative:

∂d/∂a

But we want to know how the final output L depends on a:

∂L/∂a

The chain rule lets us combine the derivatives along the path.

## 5.2 Chain rule formula

If z depends on y, and y depends on x:

x → y → z

Then:

dz/dx = (dz/dy) × (dy/dx)

In simple terms:

Multiply the derivative of the final output with respect to the intermediate value by the derivative of that intermediate value with respect to the original input.

## 5.3 Example from the video

The video uses the idea of relative speeds:

- A car travels twice as fast as a bicycle.
- A bicycle travels four times as fast as a walking person.

Therefore:

2 × 4 = 8

The car travels eight times as fast as the walking person.

The chain rule combines local relationships in the same way.

## 5.4 Local gradient vs. global gradient

This distinction is important.

- Local gradient: How one operation's output changes with respect to its immediate input.
- Global gradient: How the final output changes with respect to an earlier value in the entire graph.

Backpropagation combines local gradients to calculate global gradients.

## 5.5 Multiple paths and gradient accumulation

A value can influence the final output through multiple paths.

In that case, its total gradient is the sum of the gradient contributions from those paths.

This is why Micrograd uses:

```python
self.grad += ...
```

rather than simply assigning a new gradient.

Each path contributes to the total derivative.

---

# 6. Derivatives of Basic Operations

To perform backpropagation, Micrograd needs to know the local derivative of every supported operation.

## 6.1 Addition

Suppose:

c = a + b

The local derivatives are:

∂c/∂a = 1

∂c/∂b = 1

Therefore, if the output gradient is c.grad, both inputs receive that gradient:

```python
a.grad += 1.0 * c.grad
b.grad += 1.0 * c.grad
```

Addition passes the incoming gradient unchanged to both inputs.

## 6.2 Multiplication

Suppose:

c = a × b

The local derivatives are:

∂c/∂a = b

∂c/∂b = a

Therefore:

```python
a.grad += b.data * c.grad
b.grad += a.data * c.grad
```

The gradient for one input is multiplied by the value of the other input.

## 6.3 Power

Suppose:

y = xⁿ

Using the power rule:

dy/dx = n × xⁿ⁻¹

The backward calculation becomes:

```python
self.grad += n * (self.data ** (n - 1)) * out.grad
```

The video implements powers with a constant exponent.

## 6.4 Negation

Negation is multiplication by -1:

-x = x × (-1)

Therefore, its gradient follows the multiplication rule.

## 6.5 Subtraction

Subtraction can be represented using addition and negation:

a - b = a + (-b)

This means a separate derivative rule for subtraction is not necessary if addition and negation are already implemented.

## 6.6 Division

Division can be represented using multiplication and a negative power:

a / b = a × b⁻¹

This allows division to reuse the multiplication and power implementations.

**Key implementation idea:** More complicated operations can often be built from simpler operations that already have backward rules.

---

# 7. Implementing the Value Class

The video gradually builds the Value class, which is the core of Micrograd.

## 7.1 Initial structure

```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label
```

Important points:

- data holds the numerical value.
- grad starts at zero.
- _backward initially does nothing.
- _prev stores the previous values used to produce the current value.
- _op stores the operation.
- label helps with graph visualization.

## 7.2 Implementing addition

```python
def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)

    out = Value(
        self.data + other.data,
        (self, other),
        '+'
    )

    def _backward():
        self.grad += 1.0 * out.grad
        other.grad += 1.0 * out.grad

    out._backward = _backward
    return out
```

The method performs two jobs:

1. Forward: Calculate the addition result.
2. Backward: Define how the gradient should be passed to the inputs.

## 7.3 Implementing multiplication

```python
def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)

    out = Value(
        self.data * other.data,
        (self, other),
        '*'
    )

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward
    return out
```

Again, the forward pass calculates the result and the backward function implements the local derivative.

## 7.4 Why does _backward initially do nothing?

```python
self._backward = lambda: None
```

Not every value has a previous operation.

For example:

```python
a = Value(2.0)
```

is a leaf node. It was not produced by another operation.

Giving every node a default backward function means the backward process can safely call _backward() on every node.

## 7.5 Supporting ordinary numbers

Initially, operations expect both operands to be Value objects.

But we also want expressions such as:

```python
a + 1
a * 2
```

So the video wraps ordinary numbers inside Value objects:

```python
other = other if isinstance(other, Value) else Value(other)
```

This allows operations to work with both Value objects and normal integers or floats.

## 7.6 Understanding __rmul__

Python handles:

```python
a * 2
```

through a.__mul__(2).

But for:

```python
2 * a
```

Python initially tries multiplication from the left operand. Since the integer does not know how to multiply a Value, Python can try the right operand's reflected multiplication method.

Micrograd implements:

```python
def __rmul__(self, other):
    return self * other
```

This redirects the operation to the already implemented multiplication method.

## 7.7 Supporting Python's sum()

Python's built-in sum() starts with the integer zero.

For example:

```python
sum([1, 2, 3])
```

is effectively accumulated starting from 0.

To support expressions involving Value objects, Micrograd also needs reflected addition:

```python
def __radd__(self, other):
    return self + other
```

This allows an expression such as:

```python
sum([Value(1), Value(2)])
```

to work.

## 7.8 Building operations from other operations

The video demonstrates that not every mathematical function needs to be implemented as a completely new primitive.

For example:

- Subtraction uses addition and negation.
- Division uses multiplication and a negative power.
- More complicated expressions can be built by combining existing operations.

The important requirement is that each operation must have a correct forward calculation and a correct local backward derivative.

---

# 8. Activation Functions: tanh

## 8.1 Why do we need an activation function?

A neuron first calculates a weighted sum of its inputs and bias.

If we only used addition and multiplication throughout a network, stacking layers would still produce a linear transformation.

An activation function introduces non-linearity, allowing the network to learn more complex relationships.

## 8.2 What is tanh?

The hyperbolic tangent function is:

tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)

Its output is between -1 and 1.

It squashes the input into this range.

## 8.3 Derivative of tanh

The derivative is:

d/dx tanh(x) = 1 - tanh²(x)

If the output of tanh is t, then:

dt/dx = 1 - t²

The backward function therefore uses:

```python
self.grad += (1 - t**2) * out.grad
```

The local derivative is multiplied by the incoming gradient, following the chain rule.

## 8.4 Why is the incoming gradient multiplied?

The derivative of tanh only tells us the local relationship between its input and output.

The incoming gradient tells us how the final result depends on the tanh output.

The chain rule combines both pieces of information.

## 8.5 Implementing tanh

```python
def tanh(self):
    x = self.data
    t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)

    out = Value(t, (self,), 'tanh')

    def _backward():
        self.grad += (1 - t**2) * out.grad

    out._backward = _backward
    return out
```

Notice that tanh is implemented as one operation in the graph. It does not need to be broken down into every addition, multiplication, and exponentiation operation.

---

# 9. Backpropagation: Automating the Backward Pass

Before this point, we know how to calculate local derivatives. Now we need to apply them in the correct order throughout the graph.

## 9.1 Why can't we simply call backward on every node randomly?

Backpropagation must move from the final output towards the inputs.

If a node depends on another node, its gradient contribution must be propagated before that earlier node is processed.

Therefore, we need an appropriate ordering of the computational graph.

## 9.2 Topological ordering

The video uses a topological sort to arrange the graph's nodes.

The process:

1. Start at the final output node.
2. Visit its previous nodes recursively.
3. Continue until reaching the leaf nodes.
4. Add each node to a list after visiting its children.
5. Reverse that list for the backward pass.

This ensures that the backward functions are executed from the output towards the inputs.

## 9.3 The backward() method

```python
def backward(self):
    topo = []
    visited = set()

    def build_topo(v):
        if v not in visited:
            visited.add(v)

            for child in v._prev:
                build_topo(child)

            topo.append(v)

    build_topo(self)

    self.grad = 1.0

    for node in reversed(topo):
        node._backward()
```

## 9.4 Why do we set the output gradient to 1?

Suppose the final output is L.

When we call:

```python
L.backward()
```

We are calculating derivatives of L with respect to the earlier values.

The derivative of L with respect to itself is:

dL/dL = 1

That is why the starting gradient is set to:

```python
self.grad = 1.0
```

This initializes the backward calculation.

## 9.5 What happens during backpropagation?

- The final output begins with gradient 1.
- Its backward function calculates gradients for its immediate inputs.
- Those inputs now have gradients.
- Their backward functions propagate the gradients further.
- The process continues until the gradients reach the original input values and parameters.

**Important:** Backpropagation is repeated application of the chain rule across the computational graph.

---

# 10. From Mathematical Expressions to a Neuron

Now that the automatic differentiation engine is working, the video uses it to build an actual neural network.

## 10.1 What is a neuron?

A neuron receives input values, multiplies them by weights, adds a bias, and applies an activation function.

For two inputs:

n = x1 × w1 + x2 × w2 + b

Then:

o = tanh(n)

Where:

- x1, x2: Input values.
- w1, w2: Weights associated with those inputs.
- b: Bias.
- n: Weighted sum before activation.
- o: Final neuron output.

## 10.2 Understanding weights

Weights determine how strongly each input contributes to the weighted sum.

For example:

n = (2 × 0.5) + (3 × 0.2) + b

The first input contributes 1.0, and the second contributes 0.6.

Changing a weight changes the influence of its corresponding input.

## 10.3 Understanding bias

Bias is an additional learnable parameter added to the weighted sum.

n = x1 × w1 + x2 × w2 + b

It shifts the weighted sum independently of the input values.

For example, if:

x1 × w1 + x2 × w2 = 1.6

Then:

- If b = 0, the result is 1.6.
- If b = 2, the result is 3.6.
- If b = -2, the result is -0.4.

Bias gives the neuron additional flexibility. It can also produce a nonzero weighted sum even when all inputs are zero.

**Important:** Both weights and biases are learnable parameters. The training process adjusts both.

## 10.4 Why does the neuron use tanh?

The weighted sum can have any numerical value.

Applying tanh squashes it into a range between -1 and 1.

This introduces non-linearity into the network.

## 10.5 Implementing a neuron

```python
class Neuron:
    def __init__(self, nin):
        self.w = [
            Value(random.uniform(-1, 1))
            for _ in range(nin)
        ]

        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        act = sum(
            (wi * xi for wi, xi in zip(self.w, x)),
            self.b
        )

        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]
```

What happens here?

- nin determines the number of inputs the neuron accepts.
- Each input gets its own weight.
- The neuron also gets one bias.
- Weights and bias are initialized with random values.
- zip(self.w, x) pairs each weight with its corresponding input.
- The weighted inputs are added together with the bias.
- tanh() produces the final output.

The parameters() method returns all weights and the bias so they can be accessed and updated during training.

---

# 11. Layers and Multi-Layer Perceptrons

## 11.1 What is a layer?

A layer is a collection of neurons.

Each neuron in the layer receives the same input, but has its own independent weights and bias.

For example:

```python
Layer(2, 3)
```

Means:

- 2 inputs.
- 3 neurons.
- Each neuron has 2 weights and 1 bias.

Each neuron calculates its own output. Therefore, a layer with three neurons returns three output values.

## 11.2 Implementing a layer

```python
class Layer:
    def __init__(self, nin, nout):
        self.neurons = [
            Neuron(nin)
            for _ in range(nout)
        ]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]

        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [
            p
            for neuron in self.neurons
            for p in neuron.parameters()
        ]
```

- nin is the number of inputs each neuron accepts.
- nout is the number of neurons in the layer.
- Every neuron receives the same input list.
- Each neuron produces one output.
- The layer collects all outputs into a list.

If the layer has only one neuron, it returns a single output rather than a list containing one item.

## 11.3 What is an MLP?

MLP stands for Multi-Layer Perceptron.

It is a sequence of layers connected together.

The output of one layer becomes the input of the next layer.

For example:

```python
MLP(3, [4, 4, 1])
```

Creates:

- First layer: 3 inputs, 4 neurons.
- Second layer: 4 inputs, 4 neurons.
- Third layer: 4 inputs, 1 neuron.

## 11.4 Implementing an MLP

```python
class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts

        self.layers = [
            Layer(sz[i], sz[i + 1])
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)

        return x

    def parameters(self):
        return [
            p
            for layer in self.layers
            for p in layer.parameters()
        ]
```

The important part is:

```python
for layer in self.layers:
    x = layer(x)
```

The output of the current layer is passed into the next layer.

This is how information flows through the entire neural network.

## 11.5 What does parameters() do?

The MLP collects the parameters from every layer, which in turn collects parameters from every neuron.

The final result is a single list containing all weights and biases in the network.

This is useful because training needs to update every parameter.

---

# 12. Training a Neural Network

The video now combines everything: neurons, layers, the MLP, computational graphs, and backpropagation.

The goal is to train a network to produce desired outputs for given inputs.

## 12.1 Training dataset

The video uses four examples:

```python
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]

ys = [1.0, -1.0, -1.0, 1.0]
```

Here:

- xs contains the input examples.
- ys contains the expected target outputs.

Each input has three features, and each target is one number.

## 12.2 Making predictions

```python
ypred = [n(x) for x in xs]
```

The network receives each input and produces a prediction.

The output is initially not expected to match the targets because the weights and biases are randomly initialized.

## 12.3 What is a loss function?

A loss function measures how far the network's predictions are from the expected targets.

The video uses Mean Squared Error (MSE).

For one prediction:

Error = (Prediction - Target)²

For multiple predictions:

Loss = Sum of (Prediction - Target)² for all examples

In the video, the errors are summed rather than divided by the number of examples.

## 12.4 Implementing the loss

```python
loss = sum(
    (yout - ygt)**2
    for ygt, yout in zip(ys, ypred)
)
```

For each example:

1. Subtract the target from the prediction.
2. Square the difference.
3. Add the squared errors together.

## 12.5 Why square the errors?

Squaring the error:

- Makes negative and positive errors contribute positively.
- Gives larger errors a greater penalty.
- Produces a differentiable expression that can be used for backpropagation.

The ideal loss in this example is zero, which means every prediction exactly matches its target.

## 12.6 Backpropagating the loss

```python
loss.backward()
```

This calculates the gradient of the loss with respect to every value in the computational graph, including the neural network's weights and biases.

For example:

```python
n.layers[0].neurons[0].w[0].grad
```

Can be used to inspect the gradient of a particular weight.

The gradient tells us how changing that weight affects the final loss.

## 12.7 Understanding a negative gradient

Suppose a particular weight has a negative gradient:

dL/dw < 0

This means that slightly increasing that weight will decrease the loss locally.

If the weight is currently 0.85, a small increase in it may improve the prediction.

A positive gradient means increasing the weight would increase the loss locally.

This is the information that gradient descent uses to choose the direction of each update.

---

# 13. Gradient Descent

## 13.1 What is gradient descent?

Gradient descent is an optimization algorithm used to minimize the loss function.

Backpropagation tells us the gradients.

Gradient descent uses those gradients to update the parameters.

The update rule is:

New parameter = Old parameter - (Learning rate × Gradient)

Where:

- Parameter: A value such as a weight or bias.
- Learning rate: Controls the size of the update.
- Gradient: Derivative of the loss with respect to that parameter.

In Micrograd:

```python
p.data += -learning_rate * p.grad
```

## 13.2 Why do we subtract the gradient?

The gradient points in the direction of increasing loss locally.

But our goal is to reduce the loss.

Therefore, we move in the opposite direction.

- Positive gradient: Subtracting it decreases the parameter.
- Negative gradient: Subtracting it increases the parameter.

The correct direction depends on the gradient's sign.

## 13.3 Numerical example: Negative gradient

Suppose:

p = 0.85

p.grad = -0.3

Learning rate = 0.01

Using gradient descent:

New p = 0.85 - (0.01 × -0.3)

New p = 0.85 - (-0.003)

New p = 0.853

The parameter increases because its gradient is negative.

This is exactly what we want when increasing that parameter reduces the loss locally.

## 13.4 Numerical example: Positive gradient

Suppose:

p = 0.5

p.grad = 0.8

Learning rate = 0.1

Then:

New p = 0.5 - (0.1 × 0.8)

New p = 0.5 - 0.08

New p = 0.42

The parameter decreases because its gradient is positive.

## 13.5 Learning rate

The learning rate controls the size of each update.

For example:

```python
learning_rate = 0.01
```

- A very small learning rate can make training slow.
- A very large learning rate can cause the optimizer to overshoot.
- An excessively large learning rate can make the loss increase or even explode.

The learning rate must be chosen carefully.

## 13.6 Updating all parameters

The video uses:

```python
for p in n.parameters():
    p.data += -0.01 * p.grad
```

The MLP has 41 parameters in the demonstrated network.

This loop updates every weight and bias using its corresponding gradient.

## 13.7 The training loop

The main training process is:

1. Forward pass: Generate predictions using current parameters.
2. Calculate loss: Measure the difference between predictions and targets.
3. Backward pass: Calculate gradients for the parameters.
4. Update parameters: Use gradient descent to reduce the loss.
5. Repeat.

This repeated process is called training.

## 13.8 What happens when we train?

Initially:

- Predictions are poor.
- Loss is relatively high.
- Gradients indicate how the parameters should change.

After repeated updates:

- The parameters improve.
- Predictions move closer to the targets.
- The loss decreases.

The video demonstrates that even a very small neural network can learn the four examples.

---

# 14. An Important Training Bug: Forgetting to Reset Gradients

One of the most important practical lessons in the video is the bug Karpathy discovers in his training loop.

## 14.1 What went wrong?

The grad attribute starts at zero when a Value object is created.

During:

```python
loss.backward()
```

Gradients are accumulated using:

```python
self.grad += ...
```

After the parameter update, the gradients are still stored in the objects.

If we run another backward pass without resetting them, the new gradients get added to the previous gradients.

This means the gradients keep accumulating across training iterations.

## 14.2 Why is that a problem?

Suppose:

- First backward pass produces a gradient of 2.
- Second backward pass produces a gradient of 3.

Without resetting, the stored gradient becomes:

2 + 3 = 5

But the second training iteration should use the gradient calculated for that iteration, not the accumulated value from both iterations.

The update therefore becomes incorrect.

## 14.3 The fix: Zero gradients

Before each new backward pass, reset the gradients:

```python
for p in n.parameters():
    p.grad = 0.0
```

This ensures every backward pass starts with clean gradients.

## 14.4 Correct training loop

```python
for k in range(20):

    # Forward pass
    ypred = [n(x) for x in xs]

    # Calculate loss
    loss = sum(
        (yout - ygt)**2
        for ygt, yout in zip(ys, ypred)
    )

    # Reset gradients
    for p in n.parameters():
        p.grad = 0.0

    # Backward pass
    loss.backward()

    # Update parameters
    for p in n.parameters():
        p.data += -0.01 * p.grad
```

## 14.5 Why did the buggy version appear to work?

The video demonstrates that the buggy implementation still seemed to train the simple dataset.

However, it was effectively accumulating gradients and producing much larger updates.

The simple problem allowed the network to fit the data despite the bug.

This is dangerous because a neural network can appear to work even when its implementation is incorrect.

**Important practical lesson:** Always reset gradients before a new backward pass when using this style of gradient accumulation.

PyTorch provides a corresponding mechanism called zero_grad().

---

# 15. Tensors and PyTorch

After building Micrograd, Karpathy compares the implementation with PyTorch.

## 15.1 What is a tensor?

Micrograd operates on individual scalar values.

Modern deep learning libraries generally use tensors.

A tensor is an n-dimensional array of numerical values.

Examples:

- 0D: Scalar, such as 5.
- 1D: Vector, such as [1, 2, 3].
- 2D: Matrix, such as [[1, 2], [3, 4]].
- 3D: An array containing multiple matrices.

For example, a tensor with shape (2, 3) contains two rows and three columns.

## 15.2 What does shape mean?

The shape describes the dimensions of a tensor.

For example:

```python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print(x.shape)
```

Output:

```text
torch.Size([2, 3])
```

This means the tensor has:

- 2 rows.
- 3 columns.

## 15.3 Why does PyTorch use tensors?

Working with individual scalar values is inefficient for large neural networks.

Tensors package many scalar values together.

This makes it possible to:

- Perform operations on large arrays.
- Take advantage of computer parallelism.
- Use hardware acceleration such as GPUs.
- Train much larger networks efficiently.

**Important distinction:** The underlying mathematical principles do not change. Tensors are primarily an efficient way to represent and operate on many values together.

## 15.4 Micrograd vs. PyTorch

Micrograd:

- Works with individual scalar values.
- Built for understanding autograd.
- Small and educational.
- Operations are implemented manually.
- Not designed for large-scale training.

PyTorch:

- Works primarily with tensors.
- Built for practical deep learning.
- Large and feature-rich.
- Provides many built-in operations.
- Supports CPU and GPU computation.

## 15.5 Reproducing the example in PyTorch

Karpathy recreates the earlier scalar example using PyTorch.

The general structure is:

```python
import torch

x = torch.tensor(
    2.0,
    dtype=torch.double,
    requires_grad=True
)
```

Important arguments:

- dtype=torch.double uses double-precision floating-point values.
- requires_grad=True tells PyTorch to track operations and calculate gradients for this tensor.

PyTorch can then perform operations, run a backward pass, and expose the gradients through .grad.

## 15.6 item() in PyTorch

A one-element tensor is still a tensor object.

To retrieve its ordinary Python numerical value:

```python
x.item()
```

This extracts the single element from a one-element tensor.

## 15.7 Comparing Micrograd and PyTorch

Karpathy compares the forward and backward results from both implementations.

The results agree for the example.

This is important because it demonstrates that the small educational engine is implementing the same fundamental gradient calculations as a modern deep learning library.

---

# 16. Additional Concepts Mentioned Towards the End

The video briefly introduces some ideas that are useful to recognize, even though they are not covered in full detail.

## 16.1 ReLU

ReLU stands for Rectified Linear Unit.

It is another activation function.

ReLU(x) = max(0, x)

- If x is positive, the output is x.
- If x is negative, the output is zero.

The video mentions that Micrograd's implementation uses ReLU, while the lecture uses tanh.

Both are non-linear activation functions and can be used in MLPs.

## 16.2 Different loss functions

The video uses Mean Squared Error because it is simple and useful for demonstrating the fundamentals.

It also mentions:

- Binary cross-entropy: A loss function used for binary classification.
- Max-margin loss: Another loss function used in classification tasks.

Different problems can use different loss functions. The important requirement is that the loss should measure the behaviour we want the network to improve.

## 16.3 Batches

In the demonstration, the dataset has only four examples, so the entire dataset is processed during each iteration.

In larger datasets, processing every example in every update can be expensive.

Instead, a random subset of examples can be selected. This subset is called a batch.

The network processes that batch through:

- Forward pass.
- Loss calculation.
- Backward pass.
- Parameter update.

This is the basic idea behind batch-based training.

## 16.4 L2 regularization

The video briefly mentions L2 regularization in a more advanced demo.

It is related to generalization and controlling overfitting.

The video does not explain its mathematical details in this lecture.

## 16.5 Learning rate decay

The video also mentions reducing the learning rate as training progresses.

This is called learning rate decay.

- Larger learning rates can be useful during earlier training.
- Smaller learning rates can help make finer adjustments later.

The intention is to make the training process more stable as the network approaches a good solution.

## 16.6 Binary classification and decision boundaries

In the later Micrograd demo, the network is trained to distinguish between two groups of points, represented by two different colours.

The network learns a decision boundary that separates the groups.

This is a more complex example than the four-example demonstration, but it uses the same fundamental training process.

---

# 17. The Bigger Picture: How This Connects to LLMs

The video ends by connecting the fundamentals of neural network training to large language models.

## 17.1 Neural networks and GPT

A GPT model is also a neural network.

The scale is very different, but the fundamental training principles remain the same.

The video explains the next-token prediction task:

1. The model receives a sequence of text.
2. It processes the input.
3. It predicts the next token in the sequence.
4. Its prediction is compared with the expected next token.
5. A loss is calculated.
6. Backpropagation calculates gradients.
7. The parameters are updated through an optimization process.

## 17.2 What changes when we move from Micrograd to GPT?

Micrograd demonstration:

- 41 parameters in the example network.
- Four training examples.
- Scalar-based computation.
- MSE in the simple demonstration.
- Simple gradient descent update.

Large language model:

- Hundreds of billions of parameters can be used.
- Massive text datasets.
- Tensor-based computation.
- Cross-entropy-based objectives for next-token prediction.
- More sophisticated optimization and training techniques.

## 17.3 What stays the same?

The fundamental ideas:

1. A neural network is a mathematical function.
2. The network has learnable parameters.
3. A forward pass produces predictions.
4. A loss function measures prediction errors.
5. Backpropagation calculates gradients.
6. An optimizer updates parameters to reduce the loss.
7. The process repeats over many training iterations.

The model becomes much larger and the engineering becomes more complicated, but the basic training principles are still present.

---

# 18. Key Takeaways

- Micrograd is a small autograd engine that implements backpropagation.
- A neural network is a mathematical expression built from inputs, weights, biases, and operations.
- A derivative measures the local rate of change of an output with respect to an input.
- A computational graph stores the relationships between values and the operations that produced them.
- A gradient tells us how the final output or loss changes when a particular value changes.
- The chain rule combines local derivatives to calculate gradients across multiple operations.
- Each operation needs a forward calculation and a backward rule.
- A neuron calculates a weighted sum plus bias, then applies an activation function.
- Layers contain multiple neurons, while an MLP connects multiple layers.
- A loss function measures the difference between predictions and targets.
- Backpropagation calculates gradients; gradient descent uses them to update parameters.
- Gradients must be reset before a new backward pass when using gradient accumulation.
- Tensors make it efficient to perform operations on large collections of numerical values.
- PyTorch automates these operations, but the fundamental mathematics is the same.
- GPT models use the same broad principles of forward pass, loss, backpropagation, and parameter updates.

---

# 19. Important Formulas for Revision

1. Derivative:

   f'(x) = lim(h→0) [f(x+h) - f(x)] / h

2. Chain rule:

   dz/dx = (dz/dy) × (dy/dx)

3. Addition:

   If c = a + b:

   ∂c/∂a = 1

   ∂c/∂b = 1

4. Multiplication:

   If c = a × b:

   ∂c/∂a = b

   ∂c/∂b = a

5. Power rule:

   If y = xⁿ:

   dy/dx = n × xⁿ⁻¹

6. Tanh derivative:

   d/dx tanh(x) = 1 - tanh²(x)

7. Neuron:

   Output = tanh(x1 × w1 + x2 × w2 + ... + bias)

8. Squared error:

   Error = (Prediction - Target)²

9. Gradient descent:

   New parameter = Old parameter - (Learning rate × Gradient)

---

# 20. Important Terms

**Autograd:** Automatic calculation of gradients.

**Backpropagation:** Algorithm that calculates gradients by applying the chain rule backwards through a graph.

**Computational graph:** Representation of values and operations in a mathematical expression.

**Gradient:** Derivative of an output or loss with respect to a variable.

**Forward pass:** Computing predictions from inputs and parameters.

**Backward pass:** Computing gradients from the output towards earlier values.

**Parameter:** A learnable value, such as a weight or bias.

**Weight:** Controls the contribution of an input to a neuron.

**Bias:** An additional learnable value added to a neuron's weighted sum.

**Activation function:** Introduces non-linearity into a neural network.

**Loss function:** Measures how far predictions are from their targets.

**Gradient descent:** Updates parameters to reduce the loss.

**Learning rate:** Controls the size of parameter updates.

**Tensor:** An n-dimensional array of numerical values.

**Batch:** A subset of training examples processed together.

**Overfitting:** When a model fits training data too closely and does not generalize well.

---

# Final Understanding

The central idea of the entire video is:

A neural network makes predictions using its current parameters. A loss function measures how wrong those predictions are. Backpropagation calculates how each parameter contributes to that loss. Gradient descent uses this information to adjust the parameters in a direction that reduces the loss.

Repeating this process allows a neural network to learn.

Micrograd makes this process understandable by implementing the mathematics from scratch. PyTorch automates much of the same process and makes it efficient enough to train large neural networks.

The concepts introduced here — derivatives, computational graphs, the chain rule, backpropagation, gradients, and gradient descent — form the mathematical foundation for understanding how larger neural networks and GPT models are trained.
