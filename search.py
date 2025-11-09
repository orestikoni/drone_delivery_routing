import heapq
# import the heap queue module to maintain priority queues for efficient node selection
import time
# import time module to measure runtime performance of search algorithms


class Node:
    """
    Node class represents a single node in the search tree.
    Each node stores the state, parent reference, action taken to reach it, and path cost.
    This structure allows us to reconstruct the solution path from start to goal.
    """
    def __init__(self, state, parent=None, action=None, path_cost=0.0):
        """
        Initialize a search tree node.
        
        Args:
            state: Problem-specific state representation (e.g., (position, delivered_mask, battery))
            parent: Reference to parent Node in search tree (None for root node)
            action: The action that was taken to reach this state from parent
            path_cost: g-value (total accumulated cost from start to this node)
        """
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost

    def solution(self):
        """
        Reconstruct the sequence of actions from the initial state to this node.
        Works by walking back through parent pointers until reaching the root.
        
        Returns:
            List of actions from start to goal
        """
        node, path_back = self, []
        # Walk back through parent pointers until root (where action is None)
        while node and node.action is not None:
            path_back.append(node.action)
            node = node.parent
        # Reverse to get actions in forward order (start to goal)
        return list(reversed(path_back))

    def state_key(self):
        """
        Return a hashable key for the state to store in explored sets.
        This allows efficient duplicate detection using dictionaries.
        
        Returns:
            Tuple representing the state (position, delivery_mask, battery)
        """
        return (self.state[0], self.state[1], self.state[2])


def ucs(problem, max_nodes=None):
    """
    Uniform-Cost Search (UCS) implementation.
    Returns:
        Dictionary containing:
            - solution_state: Final goal state (or None if no solution)
            - solution_actions: List of actions from start to goal
            - path_cost: Total cost of solution path
            - nodes_expanded: Number of nodes expanded during search
            - time: Runtime in seconds
    """
    start_time = time.time()
    
    # Priority queue: stores tuples of (path_cost, tie_breaker, Node)
    # heapq maintains min-heap property for efficient extraction of lowest cost node
    frontier = []
    
    # Create root node from problem's initial state with zero cost
    start = Node(problem.initial_state(), parent=None, action=None, path_cost=0.0)
    
    # Push start node onto frontier with tie-breaker to handle equal costs
    heapq.heappush(frontier, (start.path_cost, 0, start))
    
    # Explored dictionary maps state_key -> best_g_value_found
    # Used for duplicate detection and pruning dominated paths
    explored = dict()
    
    nodes_expanded = 0
    tie = 1  # Tie-breaker counter for nodes with equal cost
    
    # Main search loop: continue until frontier is empty or max_nodes reached
    while frontier:
        # Pop node with smallest path cost (and earliest tie-breaker if tied)
        g, _, node = heapq.heappop(frontier)
        
        # Get hashable key for this state
        key = node.state_key()
        
        # Prune if we've already found a better or equal path to this state
        if key in explored and explored[key] <= node.path_cost:
            continue
        
        # Record the best path cost found for this state
        explored[key] = node.path_cost
        
        # Goal test: check if this state satisfies goal conditions
        if problem.goal_test(node.state):
            elapsed = time.time() - start_time
            return {
                'solution_state': node.state,
                'solution_actions': node.solution(),
                'path_cost': node.path_cost,
                'nodes_expanded': nodes_expanded,
                'time': elapsed
            }
        
        # Count this node as expanded
        nodes_expanded += 1
        
        # Generate all successor states by applying legal actions
        for action in problem.actions(node.state):
            # Compute resulting state after taking this action
            child_state = problem.result(node.state, action)
            
            # Compute new path cost for child using problem's path_cost method
            child_cost = problem.path_cost(node.path_cost, node.state, action, child_state)
            
            # Create child node
            child = Node(child_state, parent=node, action=action, path_cost=child_cost)
            child_key = child.state_key()
            
            # Add to frontier only if we haven't found a better path to this state
            if child_key not in explored or explored.get(child_key, float('inf')) > child.path_cost:
                heapq.heappush(frontier, (child.path_cost, tie, child))
                tie += 1
        
        # Optional cutoff for testing/debugging
        if max_nodes and nodes_expanded >= max_nodes:
            break
    
    # No solution found: frontier exhausted without reaching goal
    elapsed = time.time() - start_time
    return {
        'solution_state': None,
        'solution_actions': None,
        'path_cost': None,
        'nodes_expanded': nodes_expanded,
        'time': elapsed
    }


def a_star(problem, heuristic, max_nodes=None):
    """
    A* Search implementation. 
    Args:
        problem: Problem instance with required methods
        heuristic: Function that takes a state and returns estimated cost to goal
                   Must be admissible (never overestimate) for optimality guarantee
        max_nodes: Optional limit on nodes to expand
    
    Returns:
        Dictionary with same structure as ucs()
    """
    start_time = time.time()
    frontier = []
    
    # Create start node with zero path cost
    start = Node(problem.initial_state(), parent=None, action=None, path_cost=0.0)
    
    # Compute f-value for start: f = g + h
    start_f = start.path_cost + heuristic(start.state)
    
    # Push onto frontier with f-value as priority
    heapq.heappush(frontier, (start_f, 0, start))
    
    # Explored set tracks best g-value found for each state
    explored = dict()
    
    nodes_expanded = 0
    tie = 1  # Tie-breaker for equal f-values
    
    # Main A* loop
    while frontier:
        # Pop node with smallest f-value (most promising according to heuristic)
        f, _, node = heapq.heappop(frontier)
        
        key = node.state_key()
        
        # Prune if we've found a better path to this state already
        if key in explored and explored[key] <= node.path_cost:
            continue
        
        # Mark this state as explored with current best g-value
        explored[key] = node.path_cost
        
        # Goal test: check if we've reached a goal state
        if problem.goal_test(node.state):
            elapsed = time.time() - start_time
            return {
                'solution_state': node.state,
                'solution_actions': node.solution(),
                'path_cost': node.path_cost,
                'nodes_expanded': nodes_expanded,
                'time': elapsed
            }
        
        nodes_expanded += 1
        
        # Expand node: generate all successors
        for action in problem.actions(node.state):
            child_state = problem.result(node.state, action)
            child_cost = problem.path_cost(node.path_cost, node.state, action, child_state)
            child = Node(child_state, parent=node, action=action, path_cost=child_cost)
            
            g = child.path_cost
            child_key = child.state_key()
            
            # Skip if explored with better g-value
            if child_key in explored and explored[child_key] <= g:
                continue
            
            # Compute f = g + h for this child
            # h provides informed estimate of remaining cost to goal
            f_child = g + heuristic(child.state)
            
            # Add to frontier with f-value as priority
            heapq.heappush(frontier, (f_child, tie, child))
            tie += 1
        
        # Optional expansion limit
        if max_nodes and nodes_expanded >= max_nodes:
            break
    
    # No solution found
    elapsed = time.time() - start_time
    return {
        'solution_state': None,
        'solution_actions': None,
        'path_cost': None,
        'nodes_expanded': nodes_expanded,
        'time': elapsed
    }