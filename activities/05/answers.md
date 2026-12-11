# Ask, Verify, Teach: Deep RL

Partner 1: (Pareja, Allan Gregory D. , 2023-0493, AI tool: Claude) ·  Partner 2: (Jagonia, Andrei H. , 2023-0241, AI tool: ChatGPT) ·  Partner 3 (group of 3 only): n/a

## Warm-up (each partner, before comparing)

Partner 1:

W1. in supervised learning someone just hands you the right answer, but in RL the agent doesn't get that. it only gets a reward, like a score after each action ("that move earned +10"). that's the only feedback it has, so it has to figure out which actions were actually good by trying stuff.
W2. γ ≈ 0.836. that's where 2 = 10·γ⁹, so γ = 0.2^(1/9). if γ is higher than that, the +10 is still worth more even after discounting, so the agent waits for it. if it's lower, the agent just takes the +2 now.
W3. i'd take the longer path through the middle. every move has a 10% chance of slipping, so walking next to the cliff means a 10% chance each step of messing up and falling in, and that's a huge penalty. the agent doesn't just pick the shortest route, it goes for the best expected value. the longer way costs more steps but avoids the cliff risk, so it ends up with a better expected return.

Partner 2:

W1. In supervised learning someone gives you the right answer. What does a reinforcement learning agent get instead?
Answer: Reinforcement learning agent gets interactions and feedbacks.
Learning from interaction and feedback (rewards).
The entire Reinforcement Learning process is modeled as an Agent interacting with an Environment in a sequential decision-making loop.
Traditional Reinforcement Learning stores value for every state or state-action pair in a table.

W2. An agent can get +2 now or +10 nine steps later. Guess the discount factor γ at which it stops waiting for the +10

W3. In a 3×3 grid where every move has a 10% chance to slip, would you rather walk next to a cliff or take a longer path through the middle? Why?
Answer: I would take a longer path through the middle because it would be safer that way even if it takes me longer to travel to my goal.

## Station A (Partner 1)

**Explore:**
- A1. Slide 5 (maze demo): Episode 10 reached the trophy in 42 steps (return 4.1). It reached the trophy in 1 of the last 10 episodes, with exploration ε = 0.24.
- A2. Slide 6 (agent-environment loop): the environment returns reward R₅ = +10 and the next state S₅, and the episode ends. Total reward 16. The sequence runs S₀, A₀, R₁, S₁, ...
- A3:  Slide 8:  

y = 0.8: G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.134 = 1.34
The agent prefers Snack now → short-sighted 
Y = 0.9: G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.387 = 3.87
The agent prefers Feast later → far-sighted 


**Verify:**
- A1: ❓ The numbers come from the interactive demo (42 steps, return 4.1, ε = 0.24), which can't be checked from the slide text. The slide caption does support the idea: the agent knows nothing about the maze at first and learns which actions are dead ends (✗) or progress only by trying and getting feedback.
- A2: ✅ With rewards R₁ = 0, R₂ = +1, R₃ = +5, R₄ = 0, R₅ = +10, the total is 0 + 1 + 5 + 0 + 10 = 16. Matches. The loop S₀, A₀, R₁, S₁ matches the slide.
- A3: ✅ Checked with a script: 0.8⁹ = 0.1342 → 1.342 (rounds to 1.34), and 0.9⁹ = 0.3874 → 3.874 (rounds to 3.87). Both choices are right (1.34 < 2, so snack; 3.87 > 2, so feast). Consistent with the slide's switch point γ = 0.2^(1/9) ≈ 0.836, which sits between 0.8 and 0.9. The far-sighted / s
- Extra check (return G₀, γ = 0.9, slide 7 formula Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + ...): ✅ checked term by term with a script.

| k | γᵏ | R | γᵏ × R |
|---|---|---|---|
| 0 | 1.0000 | 0 | 0.0000 |
| 1 | 0.9000 | +1 | 0.9000 |
| 2 | 0.8100 | +5 | 4.0500 |
| 3 | 0.7290 | 0 | 0.0000 |
| 4 | 0.6561 | +10 | 6.5610 |
| | | **G₀** | **11.511** |

**Summary (3 bullets):**
- RL is a loop: the agent sees a state, takes an action, and the environment returns a reward and the next state.
- The agent isn't told the right answer. It learns which actions are good only from reward feedback, by trial and error.
- The return Gₜ adds up future rewards but discounts them by γ, so total reward (16) and discounted return (11.511) are different numbers.

**Quiz question for Partner 2** (answer at the bottom of this file): In the episode with rewards 0, +1, +5, 0, +10, the total reward is 16. Why is the return G₀ with γ = 0.9 smaller, and what is it?

## Station B (Partner 2)

**Explore:**
- B1. An agent needs a strategy, or what you call a policy.
- B2. Value functions are important as it helps us improve and evaluate the policy.
- B3. Internal model of the environment of the agent.

**Verify:**
- B1: ✅ Slide (core components): the policy π is the agent's strategy. It is deterministic, π(s) = a, or stochastic, π(a|s).
- B2: ✅ Slide: "The value function helps us evaluate and improve the policy." V(s) and Q(s,a) are predictions of future reward.
- B3: ✅ Slide: the model is the agent's internal representation of the environment, used to predict the next state and reward for a state-action pair (transition model P(s'|s,a), reward model R(s,a)). Model-free RL skips the model and learns from (s, a, r, s') samples.

**Summary (3 bullets):**
- The three core components of an RL agent are the policy, the value functions and the model.
- The policy decides what to do, and the value functions (V and Q) score how good states or actions are so the policy can be evaluated and improved.
- The model is the agent's own picture of how the environment works. Model-based RL uses one, and model-free RL learns directly from experience.

**Quiz question for Partner 1:** What is the difference between Vπ(s) and Qπ(s, a)?

## Station C (Partner 1)

Setup: 3×3 grid, s₁ s₂ s₃ / s₄ s₅ s₆ / s₇ s₈ s₉. s₉ is the goal (+10, episode ends). Moving off the grid gives −1 and the agent stays. Other moves give 0. Intended move 0.9, and the other 0.1 is split equally among the other neighbouring squares (off-grid is not counted as a slip destination). γ = 0.9, all V = 0.

**Explore:**
- C1. Q(s₈, a) = Σ P(s'|s,a) × [R + γV(s')]. From s₈ the neighbours are s₅ (Up), s₇ (Left), s₉ (Right), and Down is off the grid.

| Action | Outcomes (P × (R + γV)) | Q(s₈, a) |
|---|---|---|
| Right | s₉: 0.9×(10+0) = 9.0; s₅: 0.05×0 = 0; s₇: 0.05×0 = 0 | **9.0** |
| Up | s₅: 0.9×0 = 0; s₇: 0.05×0 = 0; s₉: 0.05×(10+0) = 0.5 | **0.5** |
| Left | s₇: 0.9×0 = 0; s₅: 0.05×0 = 0; s₉: 0.05×(10+0) = 0.5 | **0.5** |
| Down | bump, stay: 0.9×(−1+0) = −0.9; s₅: 0; s₇: 0; s₉: (0.1/3)×10 = 0.3333 | **−0.5667** |

- C2. s₆ becomes a cliff (−10, episode ends). From s₃ the only neighbours are s₂ (Left) and s₆ (Down).
  - Down: 0.9×(−10) + 0.1×(0 + 0.9·V(s₂)) = −9.0 + 0.09·V(s₂) → −9.0 with V(s₂) = 0
  - Left: 0.9×(0 + 0.9·V(s₂)) + 0.1×(−10) = −1.0 + 0.81·V(s₂) → −1.0 with V(s₂) = 0
  - Left − Down = 8 + 0.72·V(s₂), positive for any V(s₂) ≥ 0, so Left wins. Without the cliff, s₆ is a normal square next to the goal and Down (s₃ → s₆ → s₉) is the shortest route. With the cliff, Down has a 90% chance of landing on −10, and Left only reaches the cliff through the 10% slip.
- C3. After this first sweep, V(s₈) = max(9.0, 0.5, 0.5, −0.5667) = 9.0 and the greedy action is Right. The agent uses an expected value because the move is stochastic: it can't know whether it lands in s₉ or slips, so it weights each outcome by its probability.

**Verify:**
- C1: ✅ Recomputed with a script: 9.0, 0.5, 0.5, −0.5667. The Right value matches the slide's worked example (0.9 × (10 + 0.9 × 0) = 9.0).
- C2: ✅ Script gives Down = −9.0 and Left = −1.0 with the cliff. Note: with all V = 0 and no cliff, Down and Left tie at 0 on the first sweep, and Down only becomes best once V(s₆) has grown from the goal. The slide's point (take the longer, safer route when s₆ is a cliff) matches.
- C3: ✅ Matches the slide's Bellman equation, V(s) = maxₐ Σ P(s'|s,a)[R + γV(s')].

**Summary (3 bullets):**
- Q(s, a) is the probability-weighted average of immediate reward plus discounted next-state value, because moves can slip.
- V(s) takes the best action's Q value, and the greedy policy picks that action.
- A cliff next to a route makes the shortest path risky: the agent prefers the longer, safer path because its expected return is higher.

**Quiz question for Partner 2:** With all V = 0 and a 10% slip, which action in s₈ has the highest Q value on the first sweep, and what is it?

## Station D (Partner 2)

**Explore:**
- D1. Learning becomes increasingly difficult as the number of possible states or actions rises.
- D2. Deep Neural Networks is used to handle complex, high-dimensional inputs.
- D3. Deep learning can be applied where the state space is huge or high-dimensional. There is a need to learn from trial and error interactions. And when decisions are sequential in nature and will affect future states and rewards.

**Verify:**
- D1: ✅ Slide: the complexity of learning grows exponentially with the number of states or actions, which is why a Q-table stops fitting.
- D2: ✅ Slide: DNNs handle high-dimensional inputs (images, sensor data) and act as non-linear function approximators for the policy and value functions.
- D3: ✅ Matches the slide's three conditions (huge or high-dimensional state space, trial-and-error learning with no labeled dataset, sequential decisions that affect future states and rewards). The slide says deep reinforcement learning, not just deep learning.

**Summary (3 bullets):**
- A Q-table has one cell per state-action pair, so it explodes for things like raw pixels or many sensors.
- Deep RL replaces the table with neural networks: a policy network (actor) and a value or Q-network (critic).
- Use deep RL when the state space is huge, there is no labeled data to learn from, and decisions are sequential.

**Quiz question for Partner 1:** Why can't we just use a Q-table to play an Atari game from pixels?

## Teach-backs

For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

| Station | Claim the listener checked | Slide | ✅/❌ | Listener's initials | Quiz answer right? |
|---|---|---|---|---|---|
| A | The total reward in the episode is 0+1+5+0+10 = 16, but the discounted return G₀ with γ = 0.9 is 11.511, because later rewards are weighted by γᵏ. | 6–7 | ✅ | AM | The total reward is the plain sum (16). G₀ is smaller because each reward is discounted by γᵏ: 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511. |
| B | As the number of states or action increases, the difficulty level of learning increases. Classical reinforcement learning techniques such as Q-learning become inefficient since calculating and storing the Q values for all state-action pairs requires huge amounts of memory and computation. | 10-13 | ✅ | AG | 	Vπ(s) is the expected return from state s following π. Qπ(s, a) is the expected return from s after taking action a first, then following π. |
| C | Q(s₈, Right) = 0.9 × (10 + 0.9×0) + 0.05×0 + 0.05×0 = 9.0, so Right is the greedy action in s₈ on the first sweep. | 16–18 | ✅ | AM| 	Right, with Q(s₈, Right) = 9.0 (Up and Left are 0.5, Down is −0.5667). |
| D | Value functions help provide an evaluation and an improvement of the policy. State-value functions (V) evaluate the value of a certain state, while action-value functions (Q) evaluate a certain action in a given state. They enable the agent to make optimal decisions in order to achieve higher cumulative rewards. | 22-27| ✅ | AG | The number of possible screens is astronomically large, so a table can't store them or generalise to unseen ones. A neural network approximates Q (or π) across similar states. |

## Catch the AI

For both partners, the AI could not be fooled due to extensive knowledge of the topic, so they will leave this one blank.

## Exit ticket (each partner alone, no AI)

Partner 1:
E1. The four things listed on the slides are the State (Sₜ), the Action (Aₜ), the Reward (Rₜ₊₁), and the Transition probabilities, which take Sₜ and Aₜ to the next state Sₜ₊₁ and the reward. The reward is the agent's only learning signal. It is a scalar feedback from the environment that says how good the last action was.
E2. The +10 arrives three steps from now, so it is discounted by γ³:
γ³ × 10 = 0.9³ × 10 = 0.729 × 10 = 7.29
Since 7.29 < 8, the +10 three steps away is worth less than +8 right now.
E3. Every move has a 10% chance of slipping to a random adjacent cell, so walking next to the cliff risks a large negative reward. That makes the expected value of the longer, safer route through the center higher.
E4. The number of possible screens from pixels is astronomically large. A table couldn't store them all, and it couldn't generalize to screens it hasn't seen. A deep neural network replaces it as a function approximator for the Q-values (or the policy), so similar states get similar outputs. 

Partner 2:
E1. Name the four things in the agent–environment loop, and say which one is the agent’s only learning signal.
Answer:
State, Action, Reward and Transition
Reward is the agent’s only learning signal.

E2. With γ = 0.9, is +10 three steps from now worth more or less than +8 right now? Show the multiplication.
Answer: With γ = 0.9, is +10 three steps from now is less than +8 right now.

E3. In one sentence: why did the agent on slide 19 avoid walking past the cliff even though the path is shorter?
Answer: Because the punishment is too high.

E4. Why can’t we store a Q-table for an Atari game played from pixels, and what replaces it?
Answer: We can’t do that as the amount of value we store will be too much. What replaces it is Deep reinforcement learning.


## Quiz answers

- Station A: The total reward is the plain sum, 16. The return G₀ discounts each reward by γᵏ, so later rewards count for less: 0 + 0.9 + 4.05 + 0 + 6.561 = **11.511**.
- Station B: Vπ(s) is the expected return starting from state s and following policy π. Qπ(s, a) is the expected return starting from s, taking action a first, then following π.
- Station C: **Right**, with Q(s₈, Right) = **9.0** (Up and Left are 0.5, Down is −0.5667).
- Station D: The number of possible screens is astronomically large, so the table could never store them or generalise to unseen ones. A neural network approximates Q (or π) across similar states.
