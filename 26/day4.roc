import Utils exposing [transpose]

import "inputs/day4.txt" as raw_input : Str
input = raw_input.trim().split_on("\n").map(Str.to_utf8)

is_valid : List(List(U8)) -> Bool
is_valid = |matrix| {
	for row in matrix {
		as_set = Set.from_list(row)
		if (!(as_set.len() == 1 or (as_set.len() == 2 and as_set.contains('?'))))
			return False
	}
	True
}

solve_part1 : List(U8) -> U64
solve_part1 = |pattern| {
	for i in 1..<pattern.len() {
		# makes the pattern a multiple of i

		pattern_square = if (i > 1)
			pattern.concat(['?'].repeat(i - pattern.len().mod_by(i)).join())
		else
			pattern

		matrix = pattern_square.chunks_of(i) |> Utils.transpose
		if (is_valid(matrix))
			return i
	}
	pattern.len()
}

main! = |_args| {
	echo!("Part 1: ${input.map(solve_part1).sum().to_str()}\n")
	# echo!("Part 2: ${solve_part1(input.join()).to_str()}\n")
	Ok({})
}
