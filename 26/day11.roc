import "inputs/day11.txt" as raw_program : Str

Instruction : [Add(I64), Sub(I64)]

Cond : [GT(I64), LT(I64), None]

i64 : Str -> I64
i64 = |x| I64.from_str(x) ?? crash "Unable to convert ${x} into I64"

parse_instruction : Str -> (Instruction, Cond)
parse_instruction = |line| {
	match line {
		"acc = acc + ${x} if acc < ${y}" => (Add(i64(x)), LT(i64(y)))
		"acc = acc + ${x} if acc > ${y}" => (Add(i64(x)), GT(i64(y)))
		"acc = acc + ${x}" => (Add(i64(x)), None)

		"acc = ${x} - acc if acc < ${y}" => (Sub(i64(x)), LT(i64(y)))
		"acc = ${x} - acc if acc > ${y}" => (Sub(i64(x)), GT(i64(y)))
		"acc = ${x} - acc" => (Sub(i64(x)), None)

		_ => crash "Unable to parse the instruction ${line}"
	}
}

program = raw_program.trim().split_on("\n").map(parse_instruction)

execute : I64, (Instruction, Cond) -> I64
execute = |acc, (inst, cond)| {
	bool = match cond {
		None => True
		GT(y) => acc > y
		LT(y) => acc < y
	}

	if bool {
		match inst {
			Add(x) => acc + x
			Sub(x) => x - acc
		}
	} else {
		acc
	}
}

main! = |_args| {
	part1 = program.fold(2026, |acc, i| execute(acc, i))
	echo!("Part 1: ${part1.to_str()}\n")

	## At first I tried from reverse and kept a list of all the numbers in list
	## this was expensive, and ran out of memory quickly around 10M elements
	## when I printed the elements, it was obvious that many numbers are consecutive,
	## and we can do range arithmatic.
	##
	## had to write a lot of code to handle ranges. i am sure that we can do better.
	## I'll probably come back with fresh eyes to clean up the solution.

	part2_raw = program
		.rev()
		.fold([(2026, 2026)], |cs, i| execute_inverse(cs, i))

	part2 = part2_raw.map(|(s, e)| (e - s + 1)).sum()
	echo!("Part 2: ${part2.to_str()}\n")
	# dbg part2.to_list().sort().len()
	Ok({})
}

## Inclusive of both ends
MyRange : (I64, I64)

## adds a to all the elements of the range
range_add : MyRange, I64 -> MyRange
range_add = |(s, e), a| (s + a, e + a)

## Negates all the elements of the range
range_negate : MyRange -> MyRange
range_negate = |(s, e)| (-e, -s)

## Merges the consecutive ranges [a, b], [b+1, c] -> [a, c]
## Probably a better way to do this functionally!
range_merge : List(MyRange) -> List(MyRange)
range_merge = |ranges| {
	sorted = ranges.sort_with(
		|(s1, e1), (s2, e2)| {
			if (s1 < s2) Before
			else if (s2 < s1) After
			else if (e1 < e2) Before
			else if (e1 > e2) After
			else Same
		},
	)

	var $new = []
	tmp = sorted.get(0) ?? crash "empty list"
	var $cur_start = tmp.0
	var $cur_end = tmp.1
	for (s, e) in sorted {
		if s > $cur_end + 1 {
			$new = $new.append(($cur_start, $cur_end))
			$cur_start = s
			$cur_end = e
		} else {
			$cur_end = if (e >= $cur_end) e else $cur_end
		}
	}

	$new = $new.append(($cur_start, $cur_end))

	$new
}

## Keeps all the elements of the range that are less than x
range_lt : MyRange, I64 -> Try(MyRange, Str)
range_lt = |(s, e), x| {
	if (e < x) Ok((s, e))
	else if (s >= x) Err("Empty")
	else Ok((s, x - 1))
}

range_lte : MyRange, I64 -> Try(MyRange, Str)
range_lte = |(s, e), x| {
	if (e <= x) Ok((s, e))
	else if (s > x) Err("Empty")
	else Ok((s, x))
}

range_gt : MyRange, I64 -> Try(MyRange, Str)
range_gt = |(s, e), x| {
	if (s > x) Ok((s, e))
	else if (e <= x) Err("Empty")
	else Ok((x + 1, e))
}

range_gte : MyRange, I64 -> Try(MyRange, Str)
range_gte = |(s, e), x| {
	if (s >= x) Ok((s, e))
	else if (e < x) Err("Empty")
	else Ok((x, e))
}

execute_inverse : List(MyRange), (Instruction, Cond) -> List(MyRange)
execute_inverse = |out, (inst, cond)| {
	inp_cond = match cond {
		None => |x| Ok(x)
		LT(y) => |x| range_lt(x, y)
		GT(y) => |x| range_gt(x, y)
	}

	out_cond = match cond {
		None => |_| Err("to exclude")
		LT(y) => |x| range_gte(x, y)
		GT(y) => |x| range_lte(x, y)
	}

	inp = match inst {
		Add(x) => out.map(|a| range_add(a, -x)) # a-x
		Sub(x) => out.map(|a| range_add(range_negate(a), x)) # x - a
	}.keep_oks(inp_cond)

	tmp = inp.concat(out.keep_oks(out_cond))
	range_merge(tmp)
}
