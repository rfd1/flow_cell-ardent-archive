"""Renumber and normalize equation labels within a LaTeX source file."""

eq_label = "\\label{eq:"
subeq_label = "\\label{eqs:"
sub_names = tuple('abcdefghijklmnopqrstuvwxyz')


def main(f_name: str, new_name: str, prefix=""):

    def add_val(key, val, mydict):
        if key != val:
            mydict[key] = val

    eq_num = 0
    old_to_new_names = {}
    at_appendix = False
    with open(f_name, 'r') as f:
        line = next(f)
        while "\\begin{document}" not in line:
            line = next(f)

        for line in f:
            if (not at_appendix) and ("\\appendix" in line):
                at_appendix = True
            if at_appendix:
                continue

            if "\\begin{equation}" in line:
                eq_num += 1
                line = next(f)
                while "\\end{equation}" not in line:
                    if eq_label in line:
                        i_start = line.find(eq_label)
                        i_end = line.find("}", i_start)
                        add_val(line[(i_start + eq_label.find("{")):(i_end + 1)], "{eq:%s%i}" % (prefix, eq_num), old_to_new_names)

                    line = next(f)

            elif "\\begin{subequations}" in line:
                sub_num = -1
                eq_num += 1
                line = next(f)
                while "\\end{subequations}" not in line:
                    print(line)
                    if eq_label in line:
                        sub_num += 1
                        i_start = line.find(eq_label)
                        i_end = line.find("}", i_start)
                        add_val(
                            line[(i_start + eq_label.find("{")):(i_end + 1)],
                            "{eq:%s%i%s}" % (prefix, eq_num, sub_names[sub_num]),
                            old_to_new_names
                        )
                    elif subeq_label in line:
                        i_start = line.find(subeq_label)
                        i_end = line.find("}", i_start)
                        add_val(
                            line[(i_start + subeq_label.find("{")):(i_end + 1)],
                            "{eqs:%s%i}" % (prefix, eq_num),
                            old_to_new_names
                        )

                    line = next(f)
            elif "\\begin{align}" in line:
                line = next(f)
                while "\\end{align}" not in line:
                    if eq_label in line:
                        eq_num += 1
                        i_start = line.find(eq_label)
                        i_end = line.find("}", i_start)
                        add_val(
                            line[(i_start + eq_label.find("{")):(i_end + 1)],
                            "{eq:%s%i}" % (prefix, eq_num),
                            old_to_new_names
                        )

                    line = next(f)

    def str_in_liststr(str, list_strs):
        for val in list_strs:
            if str in val:
                return True
        
        return False

    def replace_liststr(key, val, list_strs):
        for i in range(len(list_strs)):
            if key in list_strs[i]:
                list_strs[i] = list_strs[i].replace(key, val)
                
        return list_strs
        


    for key, val in old_to_new_names.items():
        print(key, val)

    with open(f_name, 'r') as f, open(new_name, 'w') as g:
        new = f.readlines()

        while len(old_to_new_names.keys()) > 0:
            keys_found = []
            for key, val in old_to_new_names.items():
                # print(key, str_in_liststr(key, new))
                # print(val, str_in_liststr(val, new))
                if str_in_liststr(key, new) and (not str_in_liststr(val, new)):
                    print(len(old_to_new_names.keys()), old_to_new_names.keys(), old_to_new_names.values())
                    new = replace_liststr(key, val, new)
                    keys_found.append(key)
            
            for key in keys_found:
                old_to_new_names.pop(key)
            
        for line in new:
            g.write(line)


if __name__ == "__main__":
    main("flow-cell-1D.tex", "flow-cell-1D-new.tex")
    # main("sm.tex", "sm-new.tex", prefix="S")
