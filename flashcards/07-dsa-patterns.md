# Flashcards — 07 DSA Patterns (coding interviews)
For each card, recall the pattern, its complexity, and one example problem. Then solve that problem on the day it's scheduled.

**Q:** When do you use a hash map/set, and what is the classic example?
**A:** For O(1) lookup of "have I seen X / its index / its count?". Example: Two Sum stores value→index and checks target − x; O(n) time, O(n) space. Also Group Anagrams (key = sorted string or count tuple) and Longest Consecutive Sequence (start only at numbers whose x−1 is absent).

**Q:** When does the two-pointer pattern apply?
**A:** Sorted arrays or pairs/triples with a sum condition, palindromes, and removing duplicates in place. Example: 3Sum — sort, fix i, then move l and r inward, skipping duplicates; O(n²). Container With Most Water: move the pointer at the shorter line.

**Q:** Sliding window — the template?
**A:** Expand r. While the window is invalid, shrink l. Update the answer. Each element enters and leaves once, so O(n). Example: Longest Substring Without Repeating Characters (a set or last-index map). Variable-size windows handle "longest/shortest subarray with a property"; fixed-size windows use k.

**Q:** Binary search beyond sorted arrays?
**A:** Use it on any monotone predicate: find the first index where pred is true. Template: lo, hi = 0, n; while lo < hi: mid = (lo + hi)//2; if pred(mid): hi = mid else: lo = mid + 1. Examples: Search in Rotated Sorted Array (decide which half is sorted), Koko Eating Bananas (binary search on the answer), Median of Two Sorted Arrays. O(log n).

**Q:** What is a monotonic stack for?
**A:** Next greater/smaller element problems. Keep a stack of indices with monotone values; pop while the current element breaks the order, recording answers for the popped indices. Each index is pushed and popped once, so O(n). Examples: Daily Temperatures, Largest Rectangle in Histogram. Valid Parentheses uses a plain stack.

**Q:** Common linked-list tricks?
**A:** A dummy head node for edge cases; fast/slow pointers for cycle detection (Floyd), the middle node and the nth-from-end node; in-place reversal (prev, curr, next). Examples: Reverse Linked List, Merge Two Sorted Lists, Reorder List, LRU Cache (hash map + doubly linked list, O(1) get and put).

**Q:** Tree traversal patterns?
**A:** DFS recursion returns a value per subtree: depth, balance check, diameter (the global maximum of left + right), path sums. BFS with a queue gives level order and right-side view. A BST's in-order traversal is sorted: validate with (low, high) bounds, find the kth smallest, LCA in a BST by value comparison. O(n) time, O(h) stack.

**Q:** When do you use a heap?
**A:** Top-k, the kth largest, merging k sorted lists, scheduling, and a running median. A min-heap of size k gives the kth largest in O(n log k). Median from a data stream uses two heaps (a max-heap for the lower half, a min-heap for the upper) and rebalances so the sizes differ by ≤ 1. In Python, heapq is a min-heap; negate values for a max-heap.

**Q:** What are the graph patterns: BFS, DFS, topological sort and union-find?
**A:** BFS gives shortest paths in unweighted graphs and multi-source spread (Rotting Oranges). DFS or flood fill counts components (Number of Islands). Topological sort uses Kahn's algorithm (BFS on in-degree-0 nodes; a cycle exists if not all nodes are processed) — Course Schedule. Union-find with path compression and union by rank handles connectivity and redundant edges. All are O(V + E).

**Q:** Dijkstra — when and how?
**A:** Shortest paths with non-negative weights. Use a min-heap of (dist, node) and skip stale entries; O((V + E) log V). Example: Network Delay Time. With negative edges use Bellman-Ford; 0/1 weights can use a deque-based BFS.

**Q:** Backtracking template?
**A:** choose → recurse → un-choose; prune early. Examples: Subsets (include or exclude each element, 2ⁿ), Permutations (n!), Combination Sum (reuse allowed, so recurse from i), N-Queens, Word Search. Sort the input to skip duplicates (if i > start and a[i] == a[i−1]: continue).

**Q:** How do you approach a dynamic programming problem?
**A:** Define the state, write the recurrence, set base cases, choose the order (top-down memoization or bottom-up), and compress space if possible. 1-D examples: Climbing Stairs, House Robber (dp[i] = max(dp[i−1], dp[i−2] + x)), Coin Change (dp[a] = min(dp[a − c] + 1)), LIS (O(n²) DP or O(n log n) patience sorting). 2-D examples: Unique Paths, LCS, Edit Distance.

**Q:** What is the interval pattern?
**A:** Sort by start time and merge when the next start ≤ the current end (Merge Intervals, Insert Interval). For meeting rooms, sort starts and ends separately or use a min-heap of end times. For Non-overlapping Intervals, sort by end and greedily keep the earliest-ending interval.

**Q:** Greedy — how do you justify it?
**A:** Argue that a locally optimal choice can be extended to a global optimum (exchange argument). Examples: Jump Game (track the furthest reachable index), Gas Station, interval scheduling by earliest end, Huffman coding. If you can't prove it, fall back to DP.

**Q:** Prefix sums — when?
**A:** Range-sum queries in O(1) after O(n) preprocessing. Subarray Sum Equals K uses a hash map of prefix-sum counts (count += seen[prefix − k]). 2-D prefix sums handle matrix region sums. Product of Array Except Self uses prefix and suffix products.

**Q:** What is the interview communication checklist?
**A:** Restate the problem and clarify constraints (n size, duplicates, negatives, empty input). Give examples and edge cases. State a brute-force approach with its complexity, then optimize. Code cleanly with good names. Dry-run an example. State the final time and space complexity. Mention tests.

**Q:** What are the classic "ML coding" interview tasks?
**A:** Implement from scratch in NumPy or PyTorch: k-means, kNN, linear or logistic regression with gradient descent, softmax + cross-entropy with a stable gradient, a train/eval loop, scaled dot-product and multi-head attention, IoU and NMS, precision/recall/AUC, and a BPE merge step. Practice these in the W4 notebook under a timer.
