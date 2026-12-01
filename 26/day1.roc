import "inputs/day1.txt" as input : Str


main! = |_args| {
	input_ints = input.trim().split_on("\n").map_try(U64.from_str)?
	
	counts = input_ints.fold(
		Dict.empty(), 
		|d, k| d.update(k, |v| Ok(v.ok_or(0.I64)+1))
	).to_list()
	sorted = counts.sort_by(|(_, v)| -v)
	
	part1 = sorted.take_first(3).fold(1, |acc, (k,_)| acc*k).to_str()
	part2 = sorted.take_last(3).fold(1, |acc, (k,_)| acc*k).to_str()

	echo!("${part1}\n")
	echo!("${part2}\n")
	Ok({})
}