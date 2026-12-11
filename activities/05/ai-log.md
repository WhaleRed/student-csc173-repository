# AI logs

## Partner 1 (tool: Claude)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 1 | Warm-up | W1–W3 (what an RL agent gets, γ where +2 now vs +10 nine steps later, cliff vs middle path). | Reward not a right answer; γ ≈ 0.836 (0.2^(1/9)); take the longer safe path. | ✅ matches slides |
| 2 | A | Compute G₀ with R₁..R₅ = 0, 1, 5, 0, 10 and γ = 0.9, every term. | 0 + 0.9 + 4.05 + 0 + 6.561 = 11.511. | ✅ re-checked with a script |
| 3 | A | Verify the G₀ calc, check the γ analogy against the γ slide, check the maze robot against "trial and error". | G₀ confirmed. The ₱100 vs ₱150 analogy matches the direction but not the slide's numbers (0.967 vs 0.836). Maze caption supports trial and error. | ✅ / ❓ (demo animation not visible to the AI) |
| 4 | A | On slide 8 what happens if I put the number in the negatives? | A negative γ isn't allowed since the slides define γ ∈ [0, 1], and the deck doesn't say what happens if you force it (mathematically it would flip the sign of every other future reward). A negative reward is allowed and acts as a penalty (−1 wall bump, −10 cliff in Grid World). | ✅ |
| 5 | C | Compute Q(s₈, a) for Right, Up, Left, Down (V = 0, γ = 0.9, 10% slip), every term. | 9.0, 0.5, 0.5, −0.5667. | ✅ re-computed with a script |
| 6 | C | Why does the best action in s₃ change from Down to Left when s₆ is a cliff? | Down ≈ −9.0 vs Left ≈ −1.0 with the cliff; the cliff is 90% likely on Down. | ✅ numbers re-checked with a script |
| 7 | C | Add a third question for slides 16–18. | V(s₈) = 9.0, greedy action Right, and why expected value is used for stochastic moves. | ✅ matches Bellman slide |


## Partner 2 (tool: ChatGPT)
| # | Station | Prompt | Answer in 1–2 lines | ✅ / ❌ / ❓ |
|---|---|---|---|---|
| 1 | B | Explain the difference between Vπ(s) and Qπ(s, a) with a small grid example. Then explain why an agent with Q can choose actions without knowing the environment's transition probabilities, but an agent with only V cannot. (Slide 12 provided as a screenshot.) | V evaluates the expected return of a state, while Q evaluates the expected return of a state-action pair. Q allows direct action selection, whereas V alone generally requires transition and reward information. | ✅ |
| 2 | B | If π(Right∣s₅) = 0.7 and π(Up∣s₅) = 0.3, and the agent samples 100 actions, how many will be Right? | The expected number of Right actions is 70, but the actual count may vary because the policy is stochastic. | ✅ |
| 3 | B | Which policy is best when you don't know the environment? | A stochastic policy is generally more suitable for an unfamiliar environment because it encourages exploration, allowing the agent to discover potentially better actions and their consequences. | ❓ |
| 4 | D | Here are two tables from my lecture (slides 26 and 27 provided as screenshots). Explain in simple terms (1) why value-based methods like DQN are restricted to discrete actions, (2) what experience replay and target networks do in DQN, and (3) why REINFORCE has high variance. Keep each answer under 80 words. | Standard DQN cannot enumerate infinitely many continuous actions. Experience replay reuses past experiences, while target networks stabilize learning targets. REINFORCE has high variance because it relies on sampled episodic returns. | ❓ |
| 5 | D | How many different 84×84 grayscale images are there if each pixel has 256 levels? Give the answer as a power of 10 and show how you got it. | There are 256^7056 possible images. Using logarithms, this is approximately 10^16992.5412, or 3.48 × 10^16992. | ✅ |
| 6 | D | Which algorithm from slide 27 would you choose to teach a robot arm to play Tic-Tac-Toe, and why? | DDPG is suitable for controlling the robot arm's continuous movements, while DQN can handle discrete decisions about which square to play. Both could be combined into a single system. | ✅ |
