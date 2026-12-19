import "inputs/day10.txt" as raw_input : Str

Grid : Dict((U8, U8), [Crystal, Robot, Shelter, Path])

from_chr = |chr| {
	match chr {
		'@' => Robot
		'S' => Shelter
		'#' => Crystal
		'.' => Path
		_ => crash "unreachable ${Str.inspect(Str.from_utf8([chr]))}"
	}
}

make_grid : Str -> Grid
make_grid = |lines| {
	grid = lines.trim().split_on("\n").map(Str.to_utf8)

	grid.fold_with_index(
		Dict.empty(),
		|g, line, r|
			line.fold_with_index(
				g,
				|gg, cell, c| {
					gg.insert((r.to_u8_wrap(), c.to_u8_wrap()), from_chr(cell))
				},
			),
	)
}

nbs : Grid, (U8, U8) -> List((U8, U8))
nbs = |grid, (r, c)| {
	var $n = [(r, c + 1), (r + 1, c)]
	if r > 0 {
		$n = $n.append((r - 1, c))
	}
	if c > 0 {
		$n = $n.append((r, c - 1))
	}

	$n.keep_if(
		|rc| {
			match grid.get(rc) {
				Ok(x) => x == Path or x == Shelter
				_ => False
			}
		},
	)
}

expand_frontier : Grid, Set((U8, U8)), Set((U8, U8)) -> (Set((U8, U8)), Set((U8, U8)))
expand_frontier = |
	grid,
	explored,
	frontier,
| {
	new_frontier = frontier.to_list()
		.map(|rc| nbs(grid, rc))
		.join()
		|> Set.from_list
		.difference(explored)

	(explored.union(new_frontier), new_frontier)
}

found_shelter : Grid, Set((U8, U8)) -> Bool
found_shelter = |grid, frontier| {
	tmp = frontier.to_list().keep_oks(|rc| grid.get(rc))
	tmp.any(|cell| cell == Shelter)
}

part1 : Grid -> U64
part1 = |grid| {
	all_robots = grid.keep_if(|(_, v)| v == Robot).keys()

	var $res = []
	for (r, c) in all_robots {
		var $frontier = Set.single((r, c))
		var $this_robot_path_length = 0
		var $explored = $frontier

		while !found_shelter(grid, $frontier) {
			$this_robot_path_length = $this_robot_path_length + 1
			($explored, $frontier) = expand_frontier(grid, $explored, $frontier)
		}
		$res = $res.append($this_robot_path_length)
	}

	$res.sum()
}

grids = raw_input.split_on("\n\n").map(make_grid)

State2 : List((U8, U8))

PQ : List((State2, U64))

pq_add : PQ, State2, U64 -> PQ
pq_add = |pq, k, v| {
	new_pq = pq.append((k, v))
	pq_push_up(new_pq, pq.len())
}

pq_pop : PQ -> (PQ, (State2, U64))
pq_pop = |pq| {
	tmp = pq.get(0) ?? crash "empty heap"
	(pq_push_down(pq.drop_swap(0), 0), tmp)
}

pq_push_down : PQ, U64 -> PQ
pq_push_down = |pq, i| {
	if (pq.len() == 0)
		return pq
	var $pi = i
	var $ci = i * 2 + 1
	p = pq.get($pi) ?? crash "index error 3: ${i.to_str()} and length is ${pq.len().to_str()}"
	var $new_pq = pq
	while ($ci < $new_pq.len()) {
		c = $new_pq.get($ci) ?? crash "index error 4"
		min_i = match $new_pq.get($ci + 1) {
			Ok(d) if d.1 < c.1 => $ci + 1
			_ => $ci
		}
		min_c = $new_pq.get(min_i) ?? crash "index_error 5"
		if (min_c.1 >= p.1) break
		$new_pq = $new_pq.swap($pi, min_i) ?? crash "unreachable"
		$pi = min_i
		$ci = 2 * $pi + 1
	}

	$new_pq
}

pq_push_up : PQ, U64 -> PQ
pq_push_up = |pq, i| {
	var $ci = i
	var $new_pq = pq
	while ($ci > 0) {
		pi = ($ci - 1) / 2
		c = $new_pq.get($ci) ?? crash "index error 1"
		p = $new_pq.get(pi) ?? crash "index error 2"
		if (p.1 <= c.1) break
		$new_pq = $new_pq.swap($ci, pi) ?? crash "unreachable"
		$ci = pi
	}

	$new_pq
}

expand2 : Grid, State2 -> List(State2)
expand2 = |grid, start| {
	[(0, 1), (2, 1), (1, 0), (1, 2)].map(
		|(dr, dc)| {
			start.map(
				|(r, c)| {
					if (grid.get((r + dr - 1, c + dc - 1)).ok_or(Crystal) != Crystal)
						(r + dr - 1, c + dc - 1)
					else
						(r, c)
				},
			)
		},
	)
}

part2 : Grid -> U64
part2 = |grid| {
	find = |x| {
		grid.keep_if(|(_, v)| v == x)
			.keys()
			.sort_by(|(_, c)| c)
	}

	robots = find(Robot)
	shelters = find(Shelter)

	heuristic : State2 -> U64
	heuristic = |robot|
		robot.map2(shelters, |(r1, c1), (r2, c2)| (r2 - r1).to_u64() + (c2 - c1).to_u64()).max() ?? crash "state never empty"

	var $pq = [(robots, heuristic(robots))]
	var $explored = Set.single(robots)

	while True {
		($pq, (next_s, pred_d)) = pq_pop($pq)
		if next_s == shelters {
			return pred_d
		}
		actual_d = pred_d - heuristic(next_s)
		$explored = $explored.insert(next_s)
		neighbors = expand2(grid, next_s).drop_if(|s| $explored.contains(s))
		$pq = neighbors.fold($pq, |q, nb| pq_add(q, nb, actual_d + 1 + heuristic(nb)))
	}
}

main! = |_args| {
	res_part1 = grids.map(part1).fold(1, |a, x| a * x)
	echo!("Part 1: ${res_part1.to_str()}\n")

	res_part2 = grids.map(
		|g| {
			tmp = part2(g)
			dbg tmp
			tmp
		},
	).fold(1, |a, x| a * x)
	echo!("Part 2: ${res_part2.to_str()}")
	Ok({})
}
