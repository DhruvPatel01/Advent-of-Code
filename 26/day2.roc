import "inputs/day2.txt" as input : Str

program = input.trim().to_utf8()

waypoints = "roygbv".to_utf8()

transitions = waypoints.map(|s| waypoints.map(|e| (s, e))).join()

distance = |s, e| {
	start_i = waypoints.find_first_index(|x| x == s) ?? crash "unreachable"
	end_i = waypoints.find_first_index(|x| x == e) ?? crash "unreachable"
	if (end_i <= start_i) end_i + 6 - start_i else end_i - start_i
}

distances = transitions.map(|(s, e)| ((s, e), distance(s, e))) |> Dict.from_list

compute_total_distance : List(U8) -> U64
compute_total_distance = |a_program| {
	a_program.fold(
		('r'.U8, 0),
		|(state, acc), command| {
			jump = distances.get((state, command)) ?? crash "unreachable distance ${command.to_str()}"
			(command, acc + jump)
		},
	).1
}

main! = |_args| {
	echo!("Part1: ${compute_total_distance(program).to_str()}\n")

	counter = program.fold(Dict.empty(), |d, c| d.update(c, |v| Ok(v.ok_or(0) + 1.U64)))

	part2_order = ['r'.U8, 'v', 'b', 'g', 'y', 'o']

	new_program = part2_order.map(|c| [c].repeat(counter.get(c).ok_or(0)).join()).join()

	expect program.len() == new_program.len()

	echo!("Part2: ${compute_total_distance(new_program).to_str()}\n")

	Ok({})
}
