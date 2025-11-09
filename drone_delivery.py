import math
# math module for distance calculations and ceiling operations
import heapq
# heapq for implementing Prim's algorithm to compute MST


def mst_total_length(coords):
    """
    Compute the total weight (sum of edge lengths) of a Minimum Spanning Tree (MST)
    over the given coordinates using Prim's algorithm.
    
    An MST connects all points with minimum total edge weight. This provides a
    lower bound on the cost to visit all coordinates, making it useful for
    heuristic design in routing problems.
    
    Prim's Algorithm:
        1. Start with arbitrary node in MST
        2. Repeatedly add minimum-weight edge connecting MST to unvisited node
        3. Continue until all nodes included
    
    Time Complexity: O(N^2 log N) where N = number of coordinates
    
    Args:
        coords: List of (x, y) coordinate tuples
    
    Returns:
        Float representing total MST weight (sum of Euclidean distances)
    """
    if len(coords) <= 1:
        # Trivial case: MST of 0 or 1 nodes has zero total weight
        return 0.0
    
    n = len(coords)
    
    # Precompute all pairwise Euclidean distances
    # This is O(N^2) space but allows O(1) distance lookups
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        x1, y1 = coords[i]
        for j in range(n):
            x2, y2 = coords[j]
            # Euclidean distance formula: sqrt((x2-x1)^2 + (y2-y1)^2)
            dist[i][j] = math.hypot(x1 - x2, y1 - y2)
    
    # Track which nodes are already in the MST
    visited = [False] * n
    
    # Start MST construction from node 0 (arbitrary choice)
    visited[0] = True
    total = 0.0
    
    # Priority queue stores candidate edges: (weight, from_node, to_node)
    pq = []
    
    # Add all edges from node 0 to other nodes as initial candidates
    for j in range(1, n):
        heapq.heappush(pq, (dist[0][j], 0, j))
    
    count = 1  # Number of nodes currently in MST
    
    # Main Prim's loop: add N-1 edges to connect N nodes
    while pq and count < n:
        # Extract minimum-weight edge from priority queue
        w, i, j = heapq.heappop(pq)
        
        # Skip if destination node already in MST (stale edge)
        if visited[j]:
            continue
        
        # Accept this edge: add destination node to MST
        visited[j] = True
        total += w
        count += 1
        
        # Add edges from newly-added node to all unvisited nodes
        for k in range(n):
            if not visited[k]:
                heapq.heappush(pq, (dist[j][k], j, k))
    
    return total


class DroneDeliveryProblem:
    """
    Problem formalization for autonomous drone delivery routing with battery constraints.
    
    PROBLEM DESCRIPTION:
    A single drone must deliver packages to N customers starting from a central depot.
    The drone has limited battery capacity and must strategically manage recharging.
    
    STATE SPACE:
        State = (position_index, delivered_customers_bitmask, remaining_battery)
        - position_index: Current location (0=depot, 1..N=customers)
        - delivered_customers_bitmask: Bit i indicates if customer i delivered
        - remaining_battery: Integer battery units remaining
        
        State space size: O(N * 2^N * B) where B=max_battery
    
    ACTIONS:
        1. fly(customer_i): Fly to undelivered customer i (if battery sufficient)
        2. fly(depot): Return to depot for recharging
        3. recharge(): Recharge battery to full at depot
    
    TRANSITION MODEL:
        - Flying: Updates position, marks customer as delivered, reduces battery
        - Recharging: Resets battery to maximum, stays at depot
    
    GOAL STATE:
        All customers delivered (delivered_mask == 2^N - 1)
    
    COST FUNCTION:
        Minimize total time = flight_time + recharge_time
        - flight_time = distance / speed
        - recharge_time = fixed constant per recharge
    """
    
    def __init__(self, coords, max_battery, battery_per_unit_dist=1.0, speed=1.0, recharge_time=10.0):
        """
        Initialize the drone delivery problem instance.
        
        Args:
            coords: List of (x,y) coordinates where index 0 = depot, 1..N = customers
            max_battery: Maximum battery capacity in battery units
            battery_per_unit_dist: Battery units consumed per unit distance traveled
            speed: Flight speed in distance units per time unit
            recharge_time: Fixed time cost to fully recharge battery at depot
        """
        self.coords = coords[:]
        self.N = len(coords) - 1  # Number of customers (excludes depot)
        self.max_battery = max_battery
        self.battery_per_unit = battery_per_unit_dist
        self.speed = speed
        self.recharge_time = recharge_time
        
        # Precompute full distance matrix between all locations
        # This is O(N^2) space but makes action cost computation O(1)
        self.dist = [[0.0] * (self.N + 1) for _ in range(self.N + 1)]
        for i in range(self.N + 1):
            for j in range(self.N + 1):
                x1, y1 = self.coords[i]
                x2, y2 = self.coords[j]
                self.dist[i][j] = math.hypot(x1 - x2, y1 - y2)
        
        # Convert battery to integer to avoid floating point precision issues
        # Use ceiling to ensure we don't underestimate battery requirements
        self.max_battery = int(math.ceil(self.max_battery))
        
        # Check if any customers are unreachable by direct flight from depot
        # Note: They might still be reachable via multi-hop paths
        unreachable = []
        for i in range(1, self.N + 1):
            needed = math.ceil(self.dist[0][i] * self.battery_per_unit)
            if needed > self.max_battery:
                unreachable.append((i, self.coords[i], needed))
        
        if unreachable:
            # Warn user but don't fail: search might find indirect paths
            msg_lines = [
                f"Customer {i} at {coord} requires {need} battery (max={self.max_battery})"
                for (i, coord, need) in unreachable
            ]
            msg = "Warning: Some customers not directly reachable from depot:\n" + \
                  "\n".join(msg_lines) + \
                  "\nSearch will explore multi-hop paths if possible."
            print(msg)
    
    def initial_state(self):
        """
        Return the initial state of the problem.
        
        The drone starts at the depot (position 0) with full battery and
        no customers delivered yet (bitmask = 0).
        
        Returns:
            Tuple (position, delivered_mask, battery) = (0, 0, max_battery)
        """
        return (0, 0, self.max_battery)
    
    def goal_test(self, state):
        """
        Test if a state is a goal state.
        
        Goal condition: All N customers have been delivered to.
        This is represented by having all N bits set in the delivered_mask.
        
        Args:
            state: Tuple (position, delivered_mask, battery)
        
        Returns:
            Boolean indicating if all customers delivered
        """
        _, delivered_mask, _ = state
        # Goal mask has N bits set: 2^N - 1
        # Example: N=3 -> goal_mask = 0b111 = 7
        return delivered_mask == (1 << self.N) - 1 if self.N > 0 else True
    
    def actions(self, state):
        """
        Return list of legal actions applicable in the given state.
        
        Legal actions depend on current position, battery level, and delivery status:
            1. Fly to any undelivered customer if battery sufficient
            2. Fly back to depot if not already there
            3. Recharge at depot if battery not full
        
        Args:
            state: Tuple (position, delivered_mask, battery)
        
        Returns:
            List of action tuples: ('fly', target_index) or ('recharge', None)
        """
        pos, delivered_mask, battery = state
        acts = []
        
        # Option 1: Fly to undelivered customers with sufficient battery
        for i in range(1, self.N + 1):
            # Check if customer i has been delivered using bitmask
            bit = 1 << (i - 1)
            if not (delivered_mask & bit):
                # Customer i not yet delivered
                needed_batt = self.battery_needed(pos, i)
                if battery >= needed_batt:
                    # We have enough battery to reach this customer
                    acts.append(('fly', i))
        
        # Option 2: Return to depot if not already there
        if pos != 0:
            needed_batt = self.battery_needed(pos, 0)
            # Allow return even if battery would drop to exactly zero
            if battery >= needed_batt:
                acts.append(('fly', 0))
        
        # Option 3: Recharge at depot if battery not full
        if pos == 0 and battery < self.max_battery:
            acts.append(('recharge', None))
        
        return acts
    
    def battery_needed(self, from_idx, to_idx):
        """
        Calculate battery units required to fly from one location to another.
        
        Battery consumption is proportional to distance traveled.
        Use ceiling to ensure we don't underestimate requirements.
        
        Args:
            from_idx: Starting location index
            to_idx: Destination location index
        
        Returns:
            Integer battery units required for flight
        """
        d = self.dist[from_idx][to_idx]
        return math.ceil(d * self.battery_per_unit)
    
    def result(self, state, action):
        """
        Return the state resulting from taking an action in a given state.
        
        This is the transition model that defines state dynamics.
        Deterministic: same action in same state always produces same result.
        
        Args:
            state: Current state (position, delivered_mask, battery)
            action: Action to take ('fly', target) or ('recharge', None)
        
        Returns:
            New state tuple after applying action
        """
        pos, delivered_mask, battery = state
        act_type, arg = action
        
        if act_type == 'fly':
            to_idx = arg
            # Compute battery consumption for this flight
            needed = self.battery_needed(pos, to_idx)
            new_batt = battery - needed
            new_mask = delivered_mask
            
            # If flying to a customer, mark them as delivered
            if to_idx != 0:
                # Set bit (to_idx - 1) in the delivery bitmask
                new_mask = delivered_mask | (1 << (to_idx - 1))
            
            return (to_idx, new_mask, new_batt)
        
        elif act_type == 'recharge':
            # Recharging resets battery to full and stays at depot
            return (0, delivered_mask, self.max_battery)
        
        else:
            # Should never reach here if actions() is correct
            raise ValueError(f"Unknown action type: {act_type}")
    
    def step_cost(self, state_from, action, state_to):
        """
        Return the immediate cost of taking an action.
        
        Cost metric is time (not distance or battery).
        This aligns with real-world objective: minimize delivery time.
        
        Args:
            state_from: State before action
            action: Action taken
            state_to: State after action (not used, but included for interface)
        
        Returns:
            Float cost in time units
        """
        pos, _, _ = state_from
        act_type, arg = action
        
        if act_type == 'fly':
            to_idx = arg
            # Cost = distance / speed (time = distance/velocity)
            distance = self.dist[pos][to_idx]
            flight_time = distance / self.speed
            return flight_time
        
        elif act_type == 'recharge':
            # Fixed time cost to recharge battery
            return self.recharge_time
        
        else:
            # Unknown action has zero cost (should not occur)
            return 0.0
    
    def path_cost(self, path_cost_so_far, state_from, action, state_to):
        """
        Calculate accumulated path cost (g-value) after taking an action.
        
        This is simply additive: g(child) = g(parent) + step_cost(action)
        
        Args:
            path_cost_so_far: Current accumulated cost (g-value)
            state_from: State before action
            action: Action taken
            state_to: State after action
        
        Returns:
            New accumulated path cost
        """
        return path_cost_so_far + self.step_cost(state_from, action, state_to)
    
    def heuristic(self, state):
        """
        Admissible heuristic function for A* search.
        
        HEURISTIC DESIGN:
        h(state) = (min_dist_to_customer + MST_of_remaining_customers) / speed
        
        COMPONENTS:
            1. min_dist_to_customer: Minimum distance from current position to any
               undelivered customer. Lower bound since we must visit at least one.
            
            2. MST_of_remaining_customers: Minimum Spanning Tree weight over all
               undelivered customers. Lower bound on cost to connect them all.
        
        ADMISSIBILITY PROOF:
        - Drone must travel at least min_dist_to_customer (can't teleport)
        - Drone must traverse at least MST weight to visit all remaining customers
          (MST is provably minimum connection cost)
        - We ignore battery constraints (assume infinite battery)
          Real problem is harder, so this underestimates true cost
        - Therefore: h(state) ≤ true_cost_to_goal, making it admissible
        
        CONSISTENCY:
        - h satisfies triangle inequality due to Euclidean distances
        - Therefore h is consistent (monotonic)
        - Consistent + admissible guarantees A* optimality
        
        Args:
            state: Current state (position, delivered_mask, battery)
        
        Returns:
            Float heuristic estimate of remaining cost to goal
        """
        pos, delivered_mask, battery = state
        
        # Identify which customers remain undelivered
        remaining = [
            i for i in range(1, self.N + 1)
            if not (delivered_mask & (1 << (i - 1)))
        ]
        
        if not remaining:
            # All customers delivered: no remaining cost
            return 0.0
        
        # Component 1: Distance from current position to nearest remaining customer
        # This is optimistic since we must visit at least one customer
        h1 = min(self.dist[pos][r] for r in remaining)
        
        # Component 2: MST weight over remaining customer coordinates
        # This lower-bounds the cost to connect all remaining customers
        remaining_coords = [self.coords[i] for i in remaining]
        mst_weight = mst_total_length(remaining_coords)
        
        # Convert total distance to time using speed
        # Division by max(1e-6, speed) prevents division by zero
        return (h1 + mst_weight) / max(1e-6, self.speed)