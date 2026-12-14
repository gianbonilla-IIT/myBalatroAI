# **myBalatroAI: Programming a bot to beat Balatro**

*Idea Proposal, Introduction to Artificial Intelligence*  
*Submitted by: Gian Christian S. Bonilla*

## **I. Problem**

Balatro is a single-player roguelike card game built on poker hands. A run has eight antes. Each ante has three blinds (small, big, and boss), and each blind sets a target score. The player scores by playing up to five cards from a hand: each poker hand gives chips multiplied by a multiplier, and jokers bought in the shop between blinds increase the score. The number of hands and discards per blind is limited, money is limited, and the cards drawn are random. The target scores grow quickly, so a weak joker set or a poor play early in a run shows up as a failure in the later antes.

Playing well requires several linked decisions: which cards to play, which to discard, which jokers and other items to buy or sell, when to reroll the shop, and how much money to save. A player makes these decisions without knowing the order of the cards still in the deck or what the shop will offer next.

The problem for this project is: can a bot play the real game of Balatro from start to the end of Ante 8, using only the information a human player can see, and make its strategic decisions with search and optimization algorithms from the course?

The scope is one run from the first blind to clearing the Ante 8 boss blind. Endless mode, which continues beyond Ante 8, is outside the scope.

## 

## **II. Significance**

> * The bot plays the actual game and not a simplified model of it, so the result shows whether the algorithms work against real rules, real jokers, and real randomness.

> * The bot has no access to the run's seed, the order of the draw pile, or the contents of future shops. It decides under uncertainty from public information only, as a human player does, so a win reflects decision quality and not hidden knowledge.

> * It combines randomness with limited resources (hands, discards, and money), which is common in real planning problems.

> * Success is clear and measurable: whether the bot clears Ante 8, how often it does so, and how far it gets when it does not.

> * It shows how search algorithms can be connected to a live program through an API, with the algorithms making the decisions and ordinary code carrying them out.

> 

## **III. Algorithm to Use**

The bot combines several algorithms from the course, each assigned to the decision it suits.

**Greedy Best-First Search for choosing hands.** The candidate actions are the legal choices of up to five cards from the current hand. Each candidate is scored by an evaluation function that estimates the score the played hand would earn with the jokers currently owned, and the highest-scoring candidate that is expected to help clear the blind is played first.

**Depth-Limited Search for discards.** A discard replaces cards with unknown cards, so the bot cannot know the result. For each candidate discard, the bot looks one draw ahead: it takes the cards still in the deck, which are known as a set even though their order is not, and averages the value of the best play over the possible draws. The search is limited to this single level, which keeps it fast enough for a live game.

**Hill-Climbing for the shop and the joker build.** The state is the set of jokers and items owned plus the money held. From the current state, the bot considers every single move available (buy an item, sell a joker, reroll, or leave the shop) and takes the move that most improves the evaluated strength of the build. It repeats until no move improves it, then leaves the shop. This local search keeps the build decisions simple, and money kept for later is valued in the evaluation function so that the bot does not spend everything at once.

**Genetic Algorithm for tuning the weights.** All three decisions rely on an evaluation function with numeric weights, such as how much a multiplier joker is worth compared with a chip joker, and how much to value saving money. These weights are written first from the player's own reasoning. They form a chromosome, and a population of weight sets is created from the starting weights plus random variations. Each weight set plays real runs, and its fitness is the average number of blinds cleared, with a large bonus for clearing Ante 8\. Counting blinds cleared gives a useful signal even when wins are rare. The best weight sets are selected, combined by crossover, and mutated slightly to form the next generation. After a fixed number of generations, the best weights are kept as the final bot.

## **IV. How the Pieces Fit Together**

**Idea.** A Python program that plays real Balatro through BalatroBot, a mod for the game that serves a JSON-RPC 2.0 HTTP API on the local computer. The algorithms make the strategic decisions. Python provides the numerical tools (scoring estimates, probability calculations over the remaining deck, and the Genetic Algorithm loop) and sends the chosen action to the game, only after checking that the action is legal in the current state.

**Input.**

> * The game state returned by BalatroBot at each step: the current phase (blind selection, selecting a hand, round evaluation, shop, or game over), the cards in hand, the cards remaining in the deck, the jokers owned, the money held, hands and discards remaining, the blind's target score, and the items offered in the shop.

> * The starting weights of the evaluation function, written by hand from the player's own reasoning.

> * A restriction on information: the bot does not read or use the run's seed, the order of the draw pile, or any information about future shops.

**Processing.** The bot repeats a loop for every step of the run:

> 1. Ask BalatroBot for the current game state.

> 2. Depending on the phase, list the legal actions.

> 3. In blind selection, choose to play the blind (or skip it, if the evaluation function favors the reward).

> 4. When selecting a hand, choose the cards to play with Greedy Best-First Search, or choose cards to discard with Depth-Limited Search, depending on which has the better expected result for clearing the blind.

> 5. In the shop, run Hill-Climbing to buy, sell, or reroll, then continue to the next blind.

> 6. Send the chosen action to BalatroBot and read the updated state.

> 7. Continue until the Ante 8 boss blind is cleared (the bot wins and stops) or a blind is failed (the run ends).

Between runs, the Genetic Algorithm evaluates each weight set over several real runs, selects the best, recombines and mutates them, and repeats for a fixed number of generations.

**Output.**

> * The final bot: the weights that produced the best results.

> * Its results over a set of real runs that were not used for tuning: the win rate (Ante 8 cleared), the average ante reached, and the average final score.

> * A log of the decisions made in each run (hands played, discards, purchases, and sales), which shows how the bot reached each result.

> * A fitness-over-generations curve showing how the tuning progressed, and the final weights next to the starting weights.

**Flow summary.** BalatroBot reports the public game state, the algorithms choose a legal action (Greedy Best-First Search for hands, Depth-Limited Search for discards, Hill-Climbing for the shop), Python sends it to the game, and the Genetic Algorithm improves the weights across runs until the bot clears Ante 8\.