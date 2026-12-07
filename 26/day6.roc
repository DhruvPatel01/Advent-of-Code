## This needs refactoring. I have two functions that do more or less the same things

import "inputs/day6.txt" as raw_input : Str

u64 = |s| {
	U64.from_str(s) ?? crash "unreachable "
}

line_to_edges : Str -> List((U64, U64))
line_to_edges = |line| {
	match line.split_on("-") {
		[h, tail] => {
			u = U64.from_str(h).ok_or(0)
			tail
				.concat(",")
				.split_on(",")
				.drop_last(1).map(u64)
				.map(|v| [(u, v), (v, u)]).join()
		}
		_ => crash "unreachable ${line}"
	}
}

Graph : Dict(U64, Set(U64))

graph : Graph
graph = raw_input.trim()
	.split_on("\n")
	.map(line_to_edges).join()
	.fold(Dict.empty(), |g, (u, v)|
		g.update(u, |vs| Ok(vs.ok_or(Set.empty()).insert(v))))

width = graph.len().to_f64().sqrt().floor_to_u64_try() ?? crash "error converting to float to int"

get_frontier : Graph, U64, U64 -> Set(U64)
get_frontier = |g, start_from, d| {
	var $frontier = Set.single(start_from)
	var $explored = Set.single(start_from)

	var $distance = 0

	while $distance < d {
		$frontier = $frontier
			.fold(Set.empty(), |state, u| state.union(g.get(u).ok_or(Set.empty())))
			.difference($explored)
		$explored = $explored.union($frontier)
		$distance = $distance + 1
	}

	$frontier
}

## Returns corners if any from the given nodes
get_corners : Graph, List(U64) -> List(U64)
get_corners = |g, us| {
	us.keep_if(|u| g.get(u).ok_or(Set.empty()).len() == 2)
}

get_manhatten_distances : Graph, U64 -> Dict(U64, U64)
get_manhatten_distances = |g, from| {
	var $dist = Dict.single(from, 0)
	var $d = 0.U64
	var $frontier = Set.single(from)
	var $explored = Set.single(from)
	while $explored.len() < g.len() {
		$d = $d + 1
		$frontier = $frontier
			.fold(Set.empty(), |state, u| state.union(g.get(u).ok_or(Set.empty())))
			.difference($explored)
		$explored = $explored.union($frontier)
		$dist = $frontier.fold($dist, |d, v| d.insert(v, $d))
	}

	$dist
}

main! = |_args| {
	# echo!(Str.inspect(graph))
	a_corner = get_corners(graph, graph.keys()).get(0) ?? crash "No corner found in the grid! Impossible!"
	diagonal = get_frontier(graph, a_corner, width - 1)

	b_cornder = get_corners(graph, diagonal.to_list()).get(0) ?? crash "diagonal got to have a corner :("

	mid_point = diagonal.intersection(get_frontier(graph, b_cornder, width - 1)).to_list().get(0) ?? crash "something is wrong here"

	echo!("Part 1: ${mid_point.to_str()}\n")

	mhd_from_a = get_manhatten_distances(graph, a_corner)
	mhd_from_b = get_manhatten_distances(graph, b_cornder)

	dbg mhd_from_a.get(1)
	dbg mhd_from_b.get(1)

	dbg mhd_from_a.get(2)
	dbg mhd_from_b.get(2)
	dbg mhd_from_a.get(3)
	dbg mhd_from_b.get(3)

	dbg mhd_from_a.get(2026)
	dbg mhd_from_b.get(2026)

	## I did remaining part using pen and paper.
	## basically using above distance, I arrived at formula
	## for row and column if we assume top left is at (0,0)
	## if da is manhatten distance from a, and db from b
	## c = (da+db-40)/2, and r = (da-db+40)/2
	## than using the given coordinates for I figured
	## rows increase to the top and columns increase to the right
	## for my case. so using pen and paper, transformed the coords
	## for 2026. coordinate for 3 were not required, but provided
	## good validation to the approach. I am sure there is a better way.
	## I'll come back to this when next year to refactor it.
	Ok({})
}
