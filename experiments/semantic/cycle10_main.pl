% Load the actual entrypoint, including its unconditional !(main).
:- initialization(main, main).
main :- current_prolog_flag(argv,[Runtime,Entry]),
 directory_file_path(Runtime,'src/metta.pl',Core),ensure_loaded(Core),
 working_directory(Directory,Directory),assertz(working_dir(Directory)),
 retractall(silent(_)),assertz(silent(true)),load_metta_file(Entry,_).
