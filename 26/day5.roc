import "inputs/day5.txt" as raw_input : Str

raw_buttons = raw_input.trim().split_on(" ")

Op : [Num(U64), Mul(U64), Div(U64), Sub(U64, U64), Oct, Backspace]

parse_button : Str -> Op
parse_button = |str_btn| {
	match str_btn.to_utf8() {
		['[', d, ']'] => Num(d.to_u64() - '0')
		['[', '*', d, ']'] => Mul(d.to_u64() - '0')
		['[', '/', d, ']'] => Div(d.to_u64() - '0')
		['[', a, '-', '>', b, ']'] => Sub(a.to_u64() - '0', b.to_u64() - '0')
		['[', 'o', 'c', 't', ']'] => Oct
		['[', 'b', 'k', 's', 'p', ']'] => Backspace
		_ => crash "got unexpected button as string ${str_btn}"
	}
}

buttons : List(Op)
buttons = raw_buttons.map(parse_button)

octal : U64 -> U64
octal = |num| {
	if (num < 8) num
	else octal(num / 8) * 10 + num.mod_by(8)
}

sub : U64, U64, U64 -> U64
sub = |num, a, b| {
	stub = |n| {
		last_dig = n.mod_by(10)
		if (n == a) b
		else if (n < 10) n
		else stub(n / 10) * 10 + (if (last_dig == a) b else last_dig)
	}
	stub(num)
}

apply : U64, Op -> U64
apply = |num, op| {
	match op {
		Num(a) => num * 10 + a
		Mul(a) => num * a
		Div(a) => num / a
		Sub(a, b) => sub(num, a, b)
		Oct => octal(num)
		Backspace => num / 10
	}
}

safe_apply : U64, Op -> U64
safe_apply = |num, op| {
	res = apply(num, op)
	if (res > 9999) num
	else res
}

## all_reachable: Applies all the buttons in the current set
## to get the set of all possible numbers reachable by pressing one button

all_reachable = |current, fn| {
	current
		.to_list()
		.map(|num| buttons.map(|b| fn(num, b)))
		|> List.join
		|> Set.from_list
}

main! = |_args| {
	var $part1 = Set.from_list([0])
	for _ in 0..<3 {
		$part1 = all_reachable($part1, apply).union($part1)
	}
	echo!("Part 1: ${$part1.iter().sum().to_str()}\n")

	var $part2 = $part1
	while True {
		tmp = all_reachable($part2, safe_apply)
		if (tmp == $part2)
			break
		$part2 = $part2.union(tmp)
	}
	echo!("Part 1: ${$part2.iter().sum().to_str()}\n")

	Ok({})
}
