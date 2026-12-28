// How a relation reads from its target's side.
const INVERSE = {
  PRODUCES: "Produced by", SUPPLIES: "Supplied by", USES: "Used by", DEPENDS_ON: "Needed by", PART_OF: "Includes",
  BASED_ON: "Basis of", ACQUIRED: "Acquired by", OWNS: "Owned by", LEADS: "Led by", OPERATES_IN: "Home to",
  LOCATED_IN: "Contains", REGULATES: "Regulated by", SUED: "Sued by",
};

export function relationLabel(relation, outgoing) {
  const words = relation.toLowerCase().replaceAll("_", " ");
  return (!outgoing && INVERSE[relation]) || words[0].toUpperCase() + words.slice(1);
}
