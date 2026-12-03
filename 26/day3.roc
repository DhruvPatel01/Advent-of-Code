## Run this with roc --opt=speed day3.roc. Much faster than unoptimised version
## This code is massively unreadble. I miss list comprehension! and continue

import "inputs/day3.txt" as raw_grid : Str

raw_cells = raw_grid.trim().split_on("\n")

width = raw_cells.get(0).ok_or("").count_utf8_bytes()

height = raw_cells.len()

cells = raw_cells.map(Str.to_utf8).join() |> List.map(|x| x == '#')

get_cell = |r, c| {
	if (c >= width)
		False
	else
		cells.get(r * width + c).ok_or(False)
}

main! = |_args| {
	var $part1 = 0
	for r in 0..<height {
		for c in 0..<width {
			if get_cell(r, c) {
				for cc in (c + 1)..<width {
					if get_cell(r, cc) and get_cell(r + cc - c, c) and get_cell(r + cc - c, cc) {
						$part1 = $part1 + 1
					}
				}
			}
		}
	}

	echo!("${$part1.to_str()}\n")

	var $part2 = 0
	for r in 0..<height {
		for c in 0..<width {
			if get_cell(r, c) {
				for cc in (c + 1)..<width {
					dc = cc - c
					for dr in (0..=r) {
						if get_cell(r - dr, c + dc) and get_cell(r - dr + dc, c + dc + dr) and get_cell(r + dc, c + dr) {
							$part2 = $part2 + 1
						}
					}
				}
			}
		}
	}
	echo!("${$part2.to_str()}\n")

	# var $available_corners = []
	# for r in 0..<height
	# 	for c in 0..<width
	# 		if get_cell(r, c) {
	# 			$available_corners = $available_corners.append((r, c))
	# 		}

	# var $part2 = 0
	# for i in 0..<$available_corners.len() {
	# 	(r1, c1) = $available_corners.get(i) ?? crash "unreachable"
	# 	for j in 0..<$available_corners.len() {
	# 		(r2, c2) = $available_corners.get(j) ?? crash "unreachable"
	# 		if i != j and r2 <= r1 and c2 > c1 {
	# 			dr = r1 - r2
	# 			dc = c2 - c1
	# 			if get_cell(r1 - dr + dc, c1 + dc + dr) and get_cell(r1 + dc, c1 + dr)
	# 				{
	# 					$part2 = $part2 + 1
	# 				}
	# 		}
	# 	}
	# }
	# echo!("${$part2.to_str()}\n")
	Ok({})
}
