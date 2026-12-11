% Trusted JSON-to-term adapter. Source text is never parsed as Prolog or MeTTa.
:- use_module(library(http/json)).
:- use_module(library(readutil)).
:- use_module(library(solution_sequences)).
:- initialization(main, main).

main :-
 current_prolog_flag(argv, [Runtime|_]),
 directory_file_path(Runtime, 'src/metta.pl', Core), ensure_loaded(Core),
 retractall(silent(_)), assertz(silent(true)),
 directory_file_path(Runtime, 'lib/lib_pln.metta', PLN),
 with_output_to(string(_), load_metta_file(PLN, _)),
 reply(_{ok:true, runtime:"PeTTa", transport:1}), loop.

reply(Value) :- json_write_dict(current_output, Value, [width(0)]), nl, flush_output.
loop :- read_line_to_string(user_input, Line),
 ( Line == end_of_file -> true
 ; catch((string_length(Line,N), N =< 8388608,
          atom_json_dict(Line, Request, []),
          (call_with_time_limit(30, dispatch(Request, Result)) -> true
           ; throw(error(invalid_typed_request,Request.op))),
          reply(_{ok:true,result:Result})),
         Error, (message_to_string(Error,Text),reply(_{ok:false,error:Text}))), loop ).

% JSON objects denote query variables only; lists are expression constructors.
decode(X, Env0, Env, Y) :- is_dict(X), !,
 dict_pairs(X, _, [var-Name]), string(Name),
 ( memberchk(Name-V, Env0) -> Env=Env0 ; Env=[Name-V|Env0] ), Y=V.
decode(X, Env0, Env, Y) :- is_list(X), !, decode_list(X,Env0,Env,Y).
decode(X, Env, Env, Y) :- string(X), !, atom_string(Y,X).
decode(X, Env, Env, X) :- number(X), !.
decode_list([], E, E, []).
decode_list([X|Xs], E0,E,[Y|Ys]) :- decode(X,E0,E1,Y),decode_list(Xs,E1,E,Ys).

% Native symbols are source strings, including JSON's reserved literal names.
% Protocol booleans remain booleans; only query terms use this conversion.
encode_term(X,Y) :- is_list(X), !, maplist(encode_term,X,Y).
encode_term(X,Y) :- atom(X), !, atom_string(X,Y).
encode_term(X,X) :- number(X), !.

allowed('Message',6). allowed('Occurrence',5). allowed('Concept',4).
allowed('Alias',2). allowed('Predicate',4). allowed('Referent',4).
allowed('Event',3). allowed('Proposition',3). allowed('Assertion',9).
allowed('Evidence',3). allowed('Support',5). allowed('Active',1).
allowed('Reference',4). allowed('Hypothesis',6). allowed('Indicator',4).
allowed('DependsOn',2). allowed('Derived',6). allowed('Stage',3).
allowed('Focus',4). allowed('Supersedes',3). allowed('View',5).
allowed('Prior',4). allowed('Proposal',5). allowed('Episode',3).
allowed('Annotation',4). allowed('Contains',2).
allowed('Work',5). allowed('Refinement',6).

valid_atom([Head|Args]) :- ground([Head|Args]), allowed(Head, N), length(Args,N).
valid_removal([Head|Args]) :- memberchk(Head,['Active','Derived','DependsOn','Focus','Work']),
 valid_atom([Head|Args]).
identity_head('Message'). identity_head('Occurrence'). identity_head('Concept').
identity_head('Predicate'). identity_head('Referent'). identity_head('Event').
identity_head('Proposition'). identity_head('Assertion'). identity_head('Evidence').
identity_head('View').
identity_head('Refinement').
insert_unique(Term) :-
 (Term=[Head,ID|_],identity_head(Head),allowed(Head,Arity),Rest is Arity-1,length(Tail,Rest),
  once(match('&iter-perception',[Head,ID|Tail],Tail,Tail)),
  Term \== [Head,ID|Tail] -> throw(error(immutable_identity_conflict,[Head,ID])) ; true),
 ( once(match('&iter-perception',Term,Term,Term)) -> true
 ; 'add-atom'('&iter-perception',Term,true) ).
remove_term(Term) :- 'remove-atom'('&iter-perception',Term,true).

present(Term) :- once(match('&iter-perception',Term,Term,Term)).
guard_present(Term) :- (present(Term) -> true ; throw(error(stale_required_atom,Term))).
guard_absent(Term) :- (present(Term) -> throw(error(stale_forbidden_atom,Term)) ; true).
guards(R) :-
 (get_dict(require,R,Required) -> decode(Required,[],_,Terms),maplist(guard_present,Terms) ; true),
 (get_dict(absent,R,Absent) -> decode(Absent,[],_,Missing),maplist(guard_absent,Missing) ; true).
count_bound([Head,Limit]) :- allowed(Head,Arity),integer(Limit),Limit>0,Limit=<100000,
 length(Args,Arity),Probe is Limit+1,
 findnsols(Probe,Args,match('&iter-perception',[Head|Args],Args,Args),Values),length(Values,N),
 (N=<Limit -> true ; throw(error(native_count_admission,[Head,Limit]))).
count_bounds(R) :- (get_dict(max_counts,R,Bounds) -> decode(Bounds,[],[],Terms),maplist(count_bound,Terms) ; true).

dispatch(R, _{valid:true}) :- R.op == "validate", !,
 decode(R.add,[],EA,Adds), EA=[],maplist(valid_atom,Adds),
 decode(R.remove,[],ER,Removes), ER=[],maplist(valid_removal,Removes),
 snapshot((guards(R),maplist(insert_unique,Adds),maplist(remove_term,Removes),count_bounds(R))).
dispatch(R, Result) :- R.op == "apply", !,
 decode(R.add,[],EA,Adds), EA=[], maplist(valid_atom,Adds),
 decode(R.remove,[],ER,Removes), ER=[],maplist(valid_removal,Removes),
 atom_string(ID,R.id), atom_string(Hash,R.hash),
 transaction((
   ( once(match('&iter-perception',['Delta',ID,Old],Old,Old))
   -> (Old == Hash -> Result=_{replayed:true} ; throw(error(delta_identity_conflict,ID)))
   ; guards(R),maplist(insert_unique,Adds), maplist(remove_term,Removes),count_bounds(R),
     insert_unique(['Delta',ID,Hash]),
     ( get_dict(fault,R,"rollback") -> throw(error(injected_rollback,ID)) ; true ),
     length(Adds,NA),length(Removes,NR),Result=_{replayed:false,added:NA,removed:NR}
   ) )).
dispatch(R, Results) :- R.op == "query", !,
 decode(R.pattern,[],E,Pattern), decode(R.template,E,_,Template),
 Limit is min(100000,max(1,R.limit)),
 Probe is Limit+1,
 findnsols(Probe,Template,match('&iter-perception',Pattern,Template,Template),Native),
 length(Native,N),(N =< Limit -> true ; throw(error(query_bound_exceeded,Limit))),
 ground(Native), encode_term(Native,Results).
dispatch(R, Result) :- R.op == "stats", !,
 findall(A,'get-atoms'('&iter-perception',A),Atoms),length(Atoms,N),sort(Atoms,U),length(U,Unique),
 Result=_{atoms:N,unique_atoms:Unique}.
dispatch(R, Result) :- R.op == "pln", !,
 atom_string(Context,R.context),atom_string(Event,R.event),
 % Premises are selected from actual active, positive asserted contextual atoms.
 findall(['Sentence',[['ScopedEvent',Context,Event,Kind],[stv,0.8,0.8]],[Stamp]],
  (match('&iter-perception',['Proposition',P,Message,['Relation',Kind,['Arg','event',Event]|_]],P,P),
   match('&iter-perception',['Message',Message,Context,_,_,_,_],Message,Message),
   match('&iter-perception',['Assertion',A,Message,P,_,'POSITIVE','ASSERTED',_,'DIRECT','UNQUOTED'],A,A),
   match('&iter-perception',['Support',Evidence,A,Message,Correlation,_],Evidence,Evidence),
   match('&iter-perception',['Active',Evidence],Evidence,Evidence),
   Stamp=Correlation),Raw), sort(Raw,Facts),
 % Trusted, explicitly diagnostic rules stay contextual and cannot produce world facts.
 Rules=[['Sentence',[['Implication',['ScopedEvent',Context,Event,'predicate:overheat'],['ScopedRisk',Context,Event]],[stv,0.9,0.9]],[1]],
        ['Sentence',[['Implication',['ScopedRisk',Context,Event],['ScopedInspection',Context,Event]],[stv,0.9,0.9]],[2]]],
 append(Rules,Facts,Beliefs),
 with_output_to(string(Trace),'PLN.Query'(Facts,Beliefs,['ScopedInspection',Context,Event],12,40,40,Answer)),
 swrite(Answer,Printed),length(Facts,N),
 (Answer=[[stv,S,C],Stamps] -> Result=_{answer:Printed,strength:S,confidence:C,stamps:Stamps,premises:N,trace:Trace}
 ; Result=_{answer:Printed,strength:0.0,confidence:0.0,stamps:[],premises:N,trace:Trace}).
dispatch(R, _) :- throw(error(unsupported_request,R.op)).
