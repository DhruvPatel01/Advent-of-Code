Utils :: {}.{

	## Assume that all the rows have same width
	##     expect(transpose([[1,2],[4,5]])) == [[1,4],[2,5]]
	transpose : List(List(a)) -> List(List(a))

	transpose = |ls| {
		if (ls.len() > 0) and ((ls.get(0) ?? crash "unreachable").len() > 0) {
			height = (ls.get(0) ?? crash "unreachable").len()
			ls.fold([].repeat(height), |res, row| res.map2(row, |row2, cell| row2.append(cell)))
		} else {
			ls
		}
	}
}

module_name = "Utils module"
