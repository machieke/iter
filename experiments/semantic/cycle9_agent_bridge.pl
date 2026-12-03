% Trusted fixture invokes the actual Iter MeTTa channel/tool functions, without main/LLM.
:- use_module(library(http/json)).
:- initialization(main, main).
main :-
 current_prolog_flag(argv,[Runtime,Utils,Mode,Target,Arguments]),
 directory_file_path(Runtime,'src/metta.pl',Core),ensure_loaded(Core),
 retractall(silent(_)),assertz(silent(true)),
 with_output_to(string(CompileTrace),load_metta_file(Utils,_)),
 (Mode == receive -> receive_channel(Target,20,Result)
 ; atom_string(Arguments,ArgumentText),invoke_tool(Target,ArgumentText,20,Result)),
 json_write_dict(current_output,_{result:Result,compile_trace:CompileTrace},[width(0)]),nl.
