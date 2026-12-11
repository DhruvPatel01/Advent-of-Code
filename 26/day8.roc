main! = |_args| {
	# seed = "abcde"
	# start = 60.U64
	# length = 8.U64

	seed = "vnjqwtdb"
	start = 1683
	length = 16

	part1 = get_password(seed, start, length)
	echo!("Part 1: ${part1}\n")

	part2 = get_password(seed, 100000000000000 + start, length)
	echo!("Part 2: ${part2}\n")

	Ok({})
}

## Returns the largest n such that n*(n-1)/2 <= pos
do_search = |pos| {
	check = |n| {
		(n * (n - 1)) / 2 <= pos
	}

	var $low = 1.U64
	var $high = 2.U64

	while ($low != $high) {
		if !check($high)
			{
				$high = $low + ($high - $low) / 2
			} else {
			$low = $high
			$high = $high * 2
		}
	}
	$low
}

at_position : List(U8), U64 -> U8
at_position = |s, pos| {
	match s.get(pos) {
		Ok(x) => x
		_ => {
			n = do_search(pos - s.len())
			o = (pos - s.len()) - n * (n - 1) / 2
			at_position(s, 2 * (n - 1) - o)
		}
	}
}

get_password = |seed, start, length| {
	(start - 1..<start + length - 1)
		.iter()
		.map(|i| at_position(seed.to_utf8(), i))
		|> List.from_iter
		|> Str.from_utf8 ?? crash "unreachable"
}
